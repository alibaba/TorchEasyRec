# Copyright (c) 2026, Alibaba Group;
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#    http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from odps.apis.storage_api import SessionStatus
from requests.exceptions import ConnectionError

from tzrec.datasets import odps_dataset
from tzrec.protos import data_pb2
from tzrec.tools import keep_odps_sessions as keeper
from tzrec.utils.test_util import make_test_dir


class SharedOdpsSessionTest(unittest.TestCase):
    path = "odps://project/tables/table/dt=empty&dt=full"

    def setUp(self):
        self.manifest = Path(make_test_dir()) / "sessions.json"
        self.client = mock.Mock()
        self.client.table.schema.simple_columns = [
            SimpleNamespace(name="id", type="bigint")
        ]
        self.status = SessionStatus.NORMAL
        self.client.create_read_session.side_effect = lambda req: SimpleNamespace(
            session_id=req.required_partitions[0]
        )
        self.client.get_read_session.side_effect = self.get_session
        for name, result in (
            ("_create_odps_account", (None, "endpoint")),
            ("_create_storage_client", (None, self.client)),
        ):
            patch = mock.patch.object(odps_dataset, name, return_value=result)
            patch.start()
            self.addCleanup(patch.stop)
        self.owner = self.reader()
        self.expirations = {}
        keeper._refresh(self.owner, self.expirations)
        keeper._publish(self.manifest, self.owner)
        self.client.create_read_session.reset_mock()

    def get_session(self, req):
        return SimpleNamespace(
            session_id=req.session_id,
            record_count={"dt=empty": 0, "dt=full": 2}[req.session_id],
            session_status=self.status,
            expiration_time=int((time.time() + 24 * 3600) * 1000),
            data_schema=SimpleNamespace(
                data_columns=[SimpleNamespace(name="id", type="bigint")]
            ),
        )

    def reader(self, **kwargs):
        return odps_dataset.OdpsReader(
            self.path, 2, is_orderby_partition=True, refresh_sessions=False, **kwargs
        )

    def _rewrite_manifest(self, fn):
        manifest = json.loads(self.manifest.read_text())
        fn(manifest["sessions"])
        self.manifest.write_text(json.dumps(manifest))

    def test_publish_exports_ordered_ids(self):
        self.assertEqual(
            json.loads(self.manifest.read_text()),
            {"sessions": {self.path: ["dt=empty", "dt=full"]}},
        )

    def test_independent_readers_and_checkpoint(self):
        for _ in range(2):
            reader = self.reader(session_manifest=str(self.manifest))
            self.assertEqual(reader.session_manifest(), self.owner.session_manifest())
            self.assertEqual(reader._sess_row_counts, {"dt=empty": 0, "dt=full": 2})
            key = f"{self.path}#1#dt=full:0"
            reader.load_state_dict({key: 0})
            with self.assertRaisesRegex(RuntimeError, "Checkpoint conflicts"):
                reader.load_state_dict({f"{self.path}#1#other:0": 0, key: 0})
        self.client.create_read_session.assert_not_called()

    def test_missing_file_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.reader(session_manifest=str(self.manifest.with_suffix(".missing")))
        self.client.create_read_session.assert_not_called()

    def test_expired_session_is_rejected(self):
        self.status = SessionStatus.EXPIRED
        with self.assertRaisesRegex(RuntimeError, "EXPIRED"):
            self.reader(session_manifest=str(self.manifest))
        self.client.create_read_session.assert_not_called()

    def test_column_mismatch_is_rejected(self):
        def wrong_schema(req):
            response = self.get_session(req)
            response.data_schema.data_columns.append(
                SimpleNamespace(name="extra", type="bigint")
            )
            return response

        self.client.get_read_session.side_effect = wrong_schema
        with self.assertRaisesRegex(ValueError, "column mismatch"):
            self.reader(session_manifest=str(self.manifest))
        self.client.create_read_session.assert_not_called()

    def test_input_path_mismatch_is_rejected(self):
        self._rewrite_manifest(
            lambda sessions: sessions.__setitem__(
                "odps://project/tables/other", sessions.pop(self.path)
            )
        )
        self.client.get_read_session.reset_mock()
        with self.assertRaisesRegex(ValueError, "input paths"):
            self.reader(session_manifest=str(self.manifest))
        self.client.get_read_session.assert_not_called()
        self.client.create_read_session.assert_not_called()

    def test_session_count_mismatch_is_rejected(self):
        self._rewrite_manifest(lambda sessions: sessions[self.path].pop())
        with self.assertRaisesRegex(ValueError, "must have 2"):
            self.reader(session_manifest=str(self.manifest))
        self.client.create_read_session.assert_not_called()

    def test_invalid_and_duplicate_ids_are_rejected(self):
        for bad in ("", 123):
            self._rewrite_manifest(
                lambda sessions, bad=bad: sessions[self.path].__setitem__(0, bad)
            )
            with self.assertRaisesRegex(ValueError, "Invalid ODPS session ID"):
                self.reader(session_manifest=str(self.manifest))
        self._rewrite_manifest(
            lambda sessions: sessions.__setitem__(self.path, ["dt=empty", "dt=empty"])
        )
        with self.assertRaisesRegex(ValueError, "Duplicate ODPS session"):
            self.reader(session_manifest=str(self.manifest))
        self.client.create_read_session.assert_not_called()

    def test_publish_preserves_existing_manifest(self):
        original = self.manifest.read_bytes()
        with self.assertRaises(FileExistsError):
            keeper._publish(self.manifest, self.owner)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(list(self.manifest.parent.iterdir()), [self.manifest])

    def test_new_session_waits_for_refresh_window(self):
        self.client.get_read_session.reset_mock()
        self.assertTrue(keeper._refresh(self.owner, self.expirations))
        requests = [c.args[0] for c in self.client.get_read_session.call_args_list]
        self.assertEqual([r.session_id for r in requests], ["dt=empty", "dt=full"])
        self.assertFalse(any(r.refresh for r in requests))

    def test_refresh_retries_original_id(self):
        self.client.get_read_session.reset_mock()
        attempts = []

        def transient(req):
            response = self.get_session(req)
            if not req.refresh:
                response.expiration_time -= 13 * 3600 * 1000
                return response
            attempts.append(req.session_id)
            if len(attempts) == 1:
                raise ConnectionError("temporary connection loss")
            return response

        self.client.get_read_session.side_effect = transient
        with mock.patch.object(keeper.time, "sleep"):
            self.assertTrue(keeper._refresh(self.owner, self.expirations))
        self.assertEqual(attempts, ["dt=empty", "dt=full", "dt=empty"])
        self.client.create_read_session.assert_not_called()

    def test_refresh_recovers_after_retry_budget(self):
        self.client.get_read_session.side_effect = ConnectionError("temporary outage")
        with mock.patch.object(keeper.time, "sleep"):
            self.assertFalse(keeper._refresh(self.owner, self.expirations))
            with self.assertRaisesRegex(RuntimeError, "without a known live session"):
                keeper._refresh(self.owner, {})
        self.client.get_read_session.reset_mock(side_effect=True)
        self.client.get_read_session.side_effect = self.get_session
        self.assertTrue(keeper._refresh(self.owner, self.expirations))
        requests = [c.args[0] for c in self.client.get_read_session.call_args_list]
        self.assertEqual([r.session_id for r in requests], ["dt=empty", "dt=full"])
        self.client.create_read_session.assert_not_called()


class KeeperMainTest(unittest.TestCase):
    def setUp(self):
        self.output_dir = Path(make_test_dir()) / "sessions"
        self.config = SimpleNamespace(
            data_config=SimpleNamespace(dataset_type=data_pb2.OdpsDataset),
            feature_configs=[],
            train_input_path="odps://project/tables/table/dt=1",
        )
        self.reader = mock.Mock(spec=odps_dataset.OdpsReader)
        self.reader.iter_sessions.return_value = [("session", mock.Mock())]
        self.dataset = SimpleNamespace(_reader=self.reader)
        for patch in (
            mock.patch.object(
                keeper.config_util, "load_pipeline_config", return_value=self.config
            ),
            mock.patch.object(keeper, "_create_features", return_value=[]),
            mock.patch.object(keeper, "OdpsDataset", return_value=self.dataset),
            mock.patch.object(keeper.time, "sleep", side_effect=SystemExit),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, *args):
        with mock.patch.object(sys, "argv", ["keeper", *args]):
            with self.assertRaises(SystemExit) as ctx:
                keeper.main()
        return ctx.exception

    def test_create_publishes_generated_path(self):
        with (
            mock.patch.object(keeper, "_refresh", return_value=True),
            mock.patch.object(keeper, "_publish") as publish,
        ):
            self._run(
                "--pipeline_config_path",
                "pipeline.config",
                "--output_dir",
                str(self.output_dir),
                "--mode",
                "train",
            )
        path = publish.call_args.args[0]
        self.assertEqual(path.parent, self.output_dir)
        self.assertRegex(path.name, r"^table\.train\.\d{8}-\d{6}-\d{3}\.json$")
        self.assertTrue(self.output_dir.is_dir())
        self.assertEqual(keeper.OdpsDataset.call_args.kwargs["session_manifest"], "")
        self.assertEqual(
            keeper.OdpsDataset.call_args.args[2], self.config.train_input_path
        )

    def test_resume_attaches_existing_manifest(self):
        manifest = self.output_dir / "existing.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        with mock.patch.object(keeper, "_publish") as publish:
            self._run(
                "--pipeline_config_path",
                "pipeline.config",
                "--manifest",
                str(manifest),
            )
        publish.assert_not_called()
        self.assertEqual(
            keeper.OdpsDataset.call_args.kwargs["session_manifest"], str(manifest)
        )

    def test_resume_rejects_missing_manifest(self):
        exc = self._run(
            "--pipeline_config_path",
            "pipeline.config",
            "--manifest",
            str(self.output_dir / "missing.json"),
        )
        self.assertEqual(exc.code, 2)
        keeper.OdpsDataset.assert_not_called()
