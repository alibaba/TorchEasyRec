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
        self.client.table.schema.partitions = [
            SimpleNamespace(name="dt", type="string"),
            SimpleNamespace(name="region", type="string"),
        ]
        self.partition_columns = self.client.table.schema.partitions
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

    def get_session(self, req):
        return SimpleNamespace(
            session_id=req.session_id,
            record_count={"dt=empty": 0, "dt=full": 2, "dt=extra": 3}[req.session_id],
            session_status=SessionStatus.NORMAL,
            expiration_time=int((time.time() + 24 * 3600) * 1000),
            data_schema=SimpleNamespace(
                data_columns=[SimpleNamespace(name="id")],
                partition_columns=self.partition_columns,
            ),
        )

    def reader(self, input_path=None, is_orderby_partition=True, **kwargs):
        return odps_dataset.OdpsReader(
            input_path or self.path,
            2,
            is_orderby_partition=is_orderby_partition,
            auto_keep_alive=False,
            **kwargs,
        )

    def owner(self, **kwargs):
        owner = self.reader(**kwargs)
        self.client.create_read_session.reset_mock()
        return owner

    def create_and_publish(self, **kwargs):
        owner = self.owner(**kwargs)
        odps_dataset._refresh_sessions(owner._sess_id_to_cli, {})
        keeper._publish(self.manifest, owner)
        self.client.get_read_session.reset_mock()
        return owner

    def test_shared_sessions_and_checkpoint(self):
        owner = self.create_and_publish()
        manifest = json.loads(self.manifest.read_text())
        self.assertEqual(manifest["version"], 1)
        self.assertEqual(
            manifest["scan"],
            {
                "endpoint": "endpoint",
                "quota": "pay-as-you-go",
                "order_by_partition": True,
                "columns": [["id", "int64"], ["dt", "string"], ["region", "string"]],
            },
        )
        self.assertEqual(
            manifest["sessions"],
            {
                self.path: [
                    {"partitions": ["dt=empty"], "id": "dt=empty"},
                    {"partitions": ["dt=full"], "id": "dt=full"},
                ]
            },
        )
        original = self.manifest.read_bytes()
        with self.assertRaises(FileExistsError):
            keeper._publish(self.manifest, owner)
        self.assertEqual(self.manifest.read_bytes(), original)
        self.assertEqual(list(self.manifest.parent.iterdir()), [self.manifest])
        readers = [self.reader(session_manifest=str(self.manifest)) for _ in range(2)]
        for reader in readers:
            self.assertEqual(reader.session_manifest(), owner.session_manifest())
            self.assertEqual(reader._sess_row_counts, {"dt=empty": 0, "dt=full": 2})
        key = f"{self.path}#1#dt=full:0"
        readers[0].load_state_dict({key: 0})
        with self.assertRaisesRegex(RuntimeError, "Checkpoint conflicts"):
            readers[0].load_state_dict({f"{self.path}#1#other:0": 0, key: 0})
        self.client.create_read_session.assert_not_called()

    def test_partition_column_projection(self):
        self.partition_columns = [SimpleNamespace(name="dt")]
        selected = ["dt", "id"]
        owner = self.reader(selected_cols=selected)
        self.assertEqual(owner.schema.names, ["id", "dt"])
        requests = [c.args[0] for c in self.client.create_read_session.call_args_list]
        self.assertEqual(
            [r.required_partitions for r in requests], [["dt=empty"], ["dt=full"]]
        )
        for req in requests:
            self.assertEqual(req.required_data_columns, ["id"])
            self.assertEqual(req.required_partition_columns, ["dt"])

        keeper._publish(self.manifest, owner)
        manifest = str(self.manifest)
        attached = self.reader(selected_cols=selected, session_manifest=manifest)
        self.assertEqual(attached.schema, owner.schema)
        self.partition_columns = []
        with self.assertRaisesRegex(ValueError, "column mismatch"):
            self.reader(selected_cols=selected, session_manifest=manifest)
        with self.assertRaisesRegex(ValueError, "column mismatch"):
            owner.load_state_dict({f"{self.path}#1#dt=full:0": 0})

    def test_manifest_subset(self):
        table = "odps://project/tables/table"
        self.path = f"{table}/dt=empty&dt=full,{table}/dt=extra"
        owner = self.create_and_publish().session_manifest()["sessions"]
        entries = {
            entry["partitions"][0]: entry
            for manifest_entries in owner.values()
            for entry in manifest_entries
        }
        cases = [
            [["dt=full"]],
            [["dt=extra"], ["dt=empty"]],
            [["dt=extra", "dt=empty"]],
        ]
        manifest = str(self.manifest)
        for groups in cases:
            expected = [
                (f"{table}/{'&'.join(group)}", [entries[p] for p in group])
                for group in groups
            ]
            paths = ",".join(p for p, _ in expected)
            with self.subTest(paths=paths):
                self.client.get_read_session.reset_mock()
                reader = self.reader(paths, session_manifest=manifest)
                self.assertEqual(
                    list(reader.session_manifest()["sessions"].items()), expected
                )
                self.assertCountEqual(
                    [
                        c.args[0].session_id
                        for c in self.client.get_read_session.call_args_list
                    ],
                    [entry["id"] for _, selected in expected for entry in selected],
                )
        self.client.get_read_session.reset_mock()
        with self.assertRaisesRegex(ValueError, "missing session"):
            self.reader(f"{table}/dt=missing", session_manifest=manifest)
        self.client.get_read_session.assert_not_called()
        self.client.create_read_session.assert_not_called()

    def test_manifest_merged_path_needs_exact_match(self):
        table = "odps://project/tables/table"
        self.path = f"{table}/dt=empty&dt=full"
        self.create_and_publish(is_orderby_partition=False)
        with self.assertRaisesRegex(ValueError, "missing session"):
            self.reader(
                f"{table}/dt=empty",
                is_orderby_partition=False,
                session_manifest=str(self.manifest),
            )

    def test_invalid_manifest(self):
        self.create_and_publish()
        manifest = self.manifest.read_text()
        cases = [
            ("version", lambda m: m.__setitem__("version", 2), "version"),
            (
                "quota",
                lambda m: m["scan"].__setitem__("quota", "other"),
                "scan mismatch",
            ),
            (
                "paths",
                lambda m: m["sessions"].__setitem__(
                    "odps://project/tables/other", m["sessions"].pop(self.path)
                ),
                "missing session",
            ),
            ("count", lambda m: m["sessions"][self.path].pop(), "missing session"),
            (
                "id",
                lambda m: m["sessions"][self.path][0].__setitem__("id", 123),
                "Invalid ODPS session ID",
            ),
            (
                "duplicate",
                lambda m: m["sessions"][self.path][1].__setitem__(
                    "id", m["sessions"][self.path][0]["id"]
                ),
                "Duplicate ODPS session",
            ),
            (
                "ambiguous",
                lambda m: m["sessions"].__setitem__(
                    "odps://project/tables/table/dt=dup",
                    [dict(m["sessions"][self.path][0])],
                ),
                "multiple sessions",
            ),
        ]
        for name, mutate, error in cases:
            with self.subTest(name=name):
                case = json.loads(manifest)
                mutate(case)
                self.manifest.write_text(json.dumps(case))
                with self.assertRaisesRegex(ValueError, error):
                    self.reader(session_manifest=str(self.manifest))
        self.client.get_read_session.assert_not_called()
        self.client.create_read_session.assert_not_called()

    def test_invalid_live_session(self):
        self.create_and_publish()

        def expired(req):
            response = self.get_session(req)
            response.session_status = SessionStatus.EXPIRED
            return response

        def wrong_columns(req):
            response = self.get_session(req)
            response.data_schema.data_columns.append(SimpleNamespace(name="extra"))
            return response

        for side_effect, error, pattern in (
            (expired, RuntimeError, "EXPIRED"),
            (wrong_columns, ValueError, "column mismatch"),
        ):
            with self.subTest(pattern=pattern):
                self.client.get_read_session.side_effect = side_effect
                with self.assertRaisesRegex(error, pattern):
                    self.reader(session_manifest=str(self.manifest))
        self.client.create_read_session.assert_not_called()

    def test_refresh_window(self):
        owner = self.owner()
        self.client.get_read_session.reset_mock()
        self.assertTrue(odps_dataset._refresh_sessions(owner._sess_id_to_cli, {}))
        requests = [c.args[0] for c in self.client.get_read_session.call_args_list]
        self.assertEqual([r.session_id for r in requests], ["dt=empty", "dt=full"])
        self.assertFalse(any(r.refresh for r in requests))

        def stuck(req):
            response = self.get_session(req)
            response.expiration_time = int((time.time() + 3600) * 1000)
            return response

        self.client.get_read_session.reset_mock()
        self.client.get_read_session.side_effect = stuck
        with mock.patch.object(odps_dataset.time, "sleep"):
            self.assertFalse(odps_dataset._refresh_sessions(owner._sess_id_to_cli, {}))
        self.client.create_read_session.assert_not_called()

    def test_refresh_retry(self):
        owner = self.owner()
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
        with mock.patch.object(odps_dataset.time, "sleep"):
            self.assertTrue(odps_dataset._refresh_sessions(owner._sess_id_to_cli, {}))
        self.assertEqual(attempts, ["dt=empty", "dt=full", "dt=empty"])
        self.client.create_read_session.assert_not_called()

    def test_refresh_failure(self):
        owner = self.owner()
        expirations = {}
        self.assertTrue(
            odps_dataset._refresh_sessions(owner._sess_id_to_cli, expirations)
        )
        self.client.get_read_session.side_effect = ConnectionError("temporary outage")
        with mock.patch.object(odps_dataset.time, "sleep"):
            self.assertFalse(
                odps_dataset._refresh_sessions(owner._sess_id_to_cli, expirations)
            )
            with self.assertRaisesRegex(RuntimeError, "without a known live session"):
                odps_dataset._refresh_sessions(owner._sess_id_to_cli, {})
        self.client.create_read_session.assert_not_called()

    def test_keep_alive_stops_at_deadline(self):
        with (
            mock.patch.object(
                odps_dataset, "_refresh_sessions", return_value=True
            ) as refresh,
            mock.patch.object(odps_dataset.time, "sleep") as sleep,
        ):
            odps_dataset._keep_sessions_alive({}, time.monotonic() - 1)
        refresh.assert_called_once()
        sleep.assert_not_called()


class KeeperMainTest(unittest.TestCase):
    def setUp(self):
        self.output_dir = Path(make_test_dir()) / "sessions"
        self.config = SimpleNamespace(
            data_config=SimpleNamespace(dataset_type=data_pb2.OdpsDataset),
            feature_configs=[],
            train_input_path="odps://project/tables/table/dt=1",
            eval_input_path="odps://project/tables/table_eval/dt=1",
        )
        self.reader = mock.Mock(spec=odps_dataset.OdpsReader)
        self.reader._sess_id_to_cli = {"session": mock.Mock()}
        for patch in (
            mock.patch.object(
                keeper.config_util, "load_pipeline_config", return_value=self.config
            ),
            mock.patch.object(keeper, "_create_features"),
            mock.patch.object(
                keeper,
                "OdpsDataset",
                return_value=SimpleNamespace(_reader=self.reader),
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def _run(self, *args):
        with mock.patch.object(sys, "argv", ["keeper", *args]):
            with self.assertRaises(SystemExit) as ctx:
                keeper.main()
        return ctx.exception

    def test_main_create_and_resume(self):
        base = ["--pipeline_config_path", "pipeline.config"]
        with (
            mock.patch.object(keeper, "_refresh_sessions") as refresh,
            mock.patch.object(keeper, "_publish") as publish,
            mock.patch.object(keeper, "_keep_sessions_alive", side_effect=SystemExit),
        ):
            self._run(*base, "--output_dir", str(self.output_dir))
            path = publish.call_args.args[0]
            self.assertEqual(path.parent, self.output_dir)
            self.assertEqual(
                keeper.OdpsDataset.call_args.kwargs["session_manifest"], ""
            )
            self.assertEqual(
                keeper.OdpsDataset.call_args.args[2], self.config.train_input_path
            )
            refresh.assert_called_once_with(self.reader._sess_id_to_cli, {})
            publish.reset_mock()
            path.write_text(
                json.dumps({"sessions": {self.config.train_input_path: []}})
            )
            self._run(*base, "--manifest", str(path))
            publish.assert_not_called()
            self.assertEqual(
                keeper.OdpsDataset.call_args.kwargs["session_manifest"], str(path)
            )
        keeper.OdpsDataset.reset_mock()
        path.write_text(json.dumps({"sessions": {}}))
        exc = self._run(*base, "--manifest", str(path))
        self.assertEqual(exc.code, 2)
        keeper.OdpsDataset.assert_not_called()
        exc = self._run(*base, "--manifest", str(self.output_dir / "missing.json"))
        self.assertEqual(exc.code, 2)
        keeper.OdpsDataset.assert_not_called()

    def test_main_uses_input_override(self):
        overrides = (
            ("train", "--train_input_path", "odps://project/tables/override/dt=1"),
            ("eval", "--eval_input_path", "odps://project/tables/eval_override/dt=1"),
        )
        for mode, flag, override in overrides:
            with (
                self.subTest(mode=mode),
                mock.patch.object(keeper, "_refresh_sessions"),
                mock.patch.object(keeper, "_publish"),
                mock.patch.object(
                    keeper, "_keep_sessions_alive", side_effect=SystemExit
                ),
            ):
                self._run(
                    "--pipeline_config_path",
                    "pipeline.config",
                    "--mode",
                    mode,
                    "--output_dir",
                    str(self.output_dir),
                    flag,
                    override,
                )
            self.assertEqual(keeper.OdpsDataset.call_args.args[2], override)
