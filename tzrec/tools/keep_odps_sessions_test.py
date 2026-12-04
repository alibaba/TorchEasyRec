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
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from odps.apis.storage_api import SessionStatus
from requests.exceptions import ConnectionError

from tzrec.datasets import odps_dataset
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
        )

    def reader(self, **kwargs):
        return odps_dataset.OdpsReader(
            self.path, 2, is_orderby_partition=True, refresh_sessions=False, **kwargs
        )

    def test_independent_readers_and_checkpoint(self):
        for _ in range(2):
            reader = self.reader(session_manifest=str(self.manifest))
            self.assertEqual(reader.session_manifest(), self.owner.session_manifest())
            key = f"{self.path}#1#dt=full:0"
            reader.load_state_dict({key: 0})
            with self.assertRaisesRegex(RuntimeError, "Checkpoint conflicts"):
                reader.load_state_dict({f"{self.path}#1#other:0": 0, key: 0})
        self.client.create_read_session.assert_not_called()
        self.assertEqual(self.owner._sess_row_counts, {"dt=empty": 0, "dt=full": 2})

    def test_expiry_scan_mismatch_and_missing_file(self):
        self.status = SessionStatus.EXPIRED
        with self.assertRaisesRegex(RuntimeError, "EXPIRED"):
            self.reader(session_manifest=str(self.manifest))
        with self.assertRaisesRegex(ValueError, "quota"):
            self.reader(session_manifest=str(self.manifest), quota_name="other")
        with self.assertRaises(FileNotFoundError):
            self.reader(session_manifest=str(self.manifest.with_suffix(".missing")))
        self.client.create_read_session.assert_not_called()

    def test_reordered_partitions_are_rejected(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["sessions"][self.path].reverse()
        self.manifest.write_text(json.dumps(manifest))
        self.client.get_read_session.reset_mock()
        with self.assertRaisesRegex(ValueError, "partition mismatch.*index 0"):
            self.reader(session_manifest=str(self.manifest))
        self.client.get_read_session.assert_not_called()
        self.client.create_read_session.assert_not_called()

    def test_publish_preserves_existing_manifest(self):
        original = self.manifest.read_bytes()
        self.owner._sess_row_counts["dt=full"] = 99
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
