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
import os
import unittest
from unittest import mock

from parameterized import parameterized

from tzrec.utils.sid import bundle
from tzrec.utils.test_util import make_test_dir, parameterized_name_func


def _manifest(**kw):
    base = dict(
        bundle_uuid="uuid-v2",
        codebook=[8, 8],
        capacity=5,
        max_observed_items_per_sid=3,
        artifacts={
            bundle.SID_TO_ITEMS_ARTIFACT: bundle.ArtifactEntry(
                save_type="parquet",
                rows=4,
                location="./sid/v2/sid_to_items",
            )
        },
    )
    base.update(kw)
    return bundle.BundleManifest(**base)


class BundleLocationTest(unittest.TestCase):
    def test_odps_root_tolerates_a_trailing_slash(self) -> None:
        self.assertEqual(
            bundle.artifact_location(
                "odps://prj/tables/sid/", "v1", bundle.ITEM_TO_SID_ARTIFACT
            ),
            "odps://prj/tables/sid/generation=v1/artifact=item_to_sid",
        )


class BundleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.test_dir = make_test_dir()

    def _bundle(self, **kw):
        base = dict(
            output_path="./sid",
            item_to_sid_root="./map",
            generation="v2",
            from_generation="v1",
        )
        base.update(kw)
        return bundle.Bundle(**base)

    @parameterized.expand(
        [
            (
                "file_root",
                "./map",
                "./map/v2/item_to_sid",
                "./map/v2/delta_item_to_sid",
            ),
            (
                "odps_root",
                "odps://prj/tables/sid",
                "odps://prj/tables/sid/generation=v2/artifact=item_to_sid",
                "odps://prj/tables/sid/generation=v2/artifact=delta_item_to_sid",
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_each_family_resolves_under_its_own_root(
        self, _name, item_to_sid_root, item_path, delta_item_path
    ) -> None:
        layout = self._bundle(item_to_sid_root=item_to_sid_root)
        self.assertEqual(layout.artifact_path(bundle.ITEM_TO_SID_ARTIFACT), item_path)
        self.assertEqual(
            layout.artifact_path(bundle.DELTA_ITEM_TO_SID_ARTIFACT), delta_item_path
        )
        self.assertEqual(
            layout.artifact_path(bundle.SID_TO_ITEMS_ARTIFACT), "./sid/v2/sid_to_items"
        )
        self.assertEqual(
            layout.artifact_path(bundle.DELTA_SID_TO_ITEMS_ARTIFACT),
            "./sid/v2/delta_sid_to_items",
        )

    @parameterized.expand(
        [
            ("file_root", "./map", "CsvWriter", "./map/v1/item_to_sid/part-*.csv"),
            (
                "odps_root",
                "odps://prj/tables/sid",
                "ParquetWriter",
                "odps://prj/tables/sid/generation=v1/artifact=item_to_sid",
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_reads_come_from_the_appended_onto_generation(
        self, _name, item_to_sid_root, writer_type, item_to_sid_path
    ) -> None:
        from_bundle = bundle.Bundle(self.test_dir, item_to_sid_root, "v1", None)
        from_bundle.artifact_row_counts[bundle.SID_TO_ITEMS_ARTIFACT] = 2
        from_bundle.artifact_row_counts[bundle.ITEM_TO_SID_ARTIFACT] = 3
        from_bundle.write_manifest([8, 8], 5, 3, "int64", writer_type)
        layout = self._bundle(
            output_path=self.test_dir, item_to_sid_root=item_to_sid_root
        )
        self.assertEqual(
            layout.from_artifact_path(bundle.ITEM_TO_SID_ARTIFACT), item_to_sid_path
        )
        self.assertEqual(
            layout.from_artifact_path(bundle.SID_TO_ITEMS_ARTIFACT),
            os.path.join(self.test_dir, "v1", "sid_to_items", "part-*.parquet"),
        )

    def test_append_reads_the_previous_odps_table_after_renaming_the_id(self) -> None:
        old = bundle.Bundle(self.test_dir, "odps://prj/tables/old", "v1", None)
        old.artifact_row_counts[bundle.ITEM_TO_SID_ARTIFACT] = 1
        old.write_manifest([8, 8], 5, 1, "int64", "OdpsWriter")
        current = self._bundle(
            output_path=self.test_dir,
            item_to_sid_root="odps://prj/tables/new",
            item_id_field="itemid",
        )
        self.assertEqual(
            current.from_artifact_path(bundle.ITEM_TO_SID_ARTIFACT),
            old.artifact_path(bundle.ITEM_TO_SID_ARTIFACT),
        )
        self.assertEqual(
            current.artifact_path(bundle.ITEM_TO_SID_ARTIFACT),
            "odps://prj/tables/new/generation=v2/artifact=item_to_sid",
        )

    def test_an_odps_output_path_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "always files"):
            self._bundle(output_path="odps://prj/tables/g", from_generation=None)

    @parameterized.expand(
        [
            (
                "odps_item_to_sid",
                "odps://prj/tables/sid",
                bundle.ITEM_TO_SID_ARTIFACT,
                "ParquetWriter",
                "odps",
                "odps://prj/tables/sid/generation=v2/artifact=item_to_sid",
            ),
            (
                "file_item_to_sid",
                "./map",
                bundle.ITEM_TO_SID_ARTIFACT,
                "CsvWriter",
                "csv",
                "./map/v2/item_to_sid",
            ),
            (
                "serving_set_under_a_csv_writer",
                "./map",
                bundle.SID_TO_ITEMS_ARTIFACT,
                "CsvWriter",
                "parquet",
                "{out}/v2/sid_to_items",
            ),
        ],
        name_func=parameterized_name_func,
    )
    def test_write_manifest_records_artifact_locations_and_formats(
        self, _name, item_to_sid_root, artifact, writer_type, save_type, location
    ) -> None:
        published = self._bundle(
            output_path=self.test_dir,
            item_to_sid_root=item_to_sid_root,
            from_generation=None,
        )
        published.artifact_row_counts[artifact] = 4
        published.write_manifest([8, 8], 5, 3, "int64", writer_type)
        path = bundle.manifest_path(self.test_dir, "v2")
        entry = bundle.read_manifest(path).artifacts[artifact]
        self.assertEqual(entry.save_type, save_type)
        self.assertEqual(entry.location, location.format(out=self.test_dir))

    def test_write_manifest_round_trips_every_field_through_disk(self) -> None:
        from_bundle = bundle.Bundle(self.test_dir, "./map", "v1", None)
        from_bundle.artifact_row_counts[bundle.SID_TO_ITEMS_ARTIFACT] = 1
        from_bundle.write_manifest([8, 8], 5, 7, "int64", "ParquetWriter")
        appended = bundle.Bundle(self.test_dir, "./map", "v2", "v1")
        appended.artifact_row_counts[bundle.SID_TO_ITEMS_ARTIFACT] = 4

        appended.write_manifest([8, 8], 5, 3, "int64", "ParquetWriter")
        path = bundle.manifest_path(self.test_dir, "v2")
        self.assertFalse(os.path.exists(path + ".tmp"))
        self.assertEqual(
            bundle.read_manifest(path),
            _manifest(
                bundle_uuid=appended.uuid,
                since_bundle_uuid=from_bundle.uuid,
                max_observed_items_per_sid=7,
                item_id_type="int64",
                artifacts={
                    bundle.SID_TO_ITEMS_ARTIFACT: bundle.ArtifactEntry(
                        save_type="parquet",
                        rows=4,
                        location=os.path.join(self.test_dir, "v2", "sid_to_items"),
                    )
                },
            ),
        )

    def test_remove_generation_deletes_only_the_odps_partitions(self) -> None:
        layout = self._bundle(
            output_path=self.test_dir,
            item_to_sid_root="odps://prj/tables/items/ds=20261019",
        )
        partition_spec = "ds=20261019,generation=v2,artifact=item_to_sid"
        with (
            mock.patch.object(
                bundle, "_create_odps_account", return_value=(None, "url")
            ),
            mock.patch.object(bundle, "ODPS") as odps,
        ):
            table = odps.return_value.get_table.return_value
            table.table_schema.names = ["item_id"]
            table.iterate_partitions.side_effect = [
                iter([]),
                iter([mock.Mock(partition_spec=partition_spec)]),
            ]
            layout.prepare_generation(rank=0)
            layout.remove_generation()
            table.delete_partition.assert_called_once_with(
                partition_spec, if_exists=True
            )
            odps.return_value.delete_table.assert_not_called()
        self.assertFalse(os.path.exists(os.path.join(self.test_dir, "v2")))

    def test_failed_manifest_replace_does_not_mark_generation_complete(self) -> None:
        layout = bundle.Bundle(self.test_dir, "./map", "v1", None)
        path = bundle.manifest_path(self.test_dir, "v1")
        with mock.patch.object(
            bundle.os, "replace", side_effect=OSError("manifest replace failed")
        ):
            with self.assertRaisesRegex(OSError, "manifest replace failed"):
                layout.write_manifest([8, 8], 5, 3, "int64", "ParquetWriter")

        self.assertEqual(bundle.read_manifest(path + ".tmp").bundle_uuid, layout.uuid)
        with self.assertRaisesRegex(FileNotFoundError, "did not finish"):
            bundle.read_manifest(path)


class BundleManifestTest(unittest.TestCase):
    def test_absent_optional_fields_are_omitted_not_null(self) -> None:
        payload = json.loads(_manifest().to_json())
        self.assertNotIn("since_bundle_uuid", payload)
        self.assertNotIn("item_id_field", payload)
        manifest = bundle.BundleManifest.from_json(json.dumps(payload))
        self.assertEqual(manifest.item_id_field, "item_id")
        self.assertIn("location", payload["artifacts"][bundle.SID_TO_ITEMS_ARTIFACT])

    def test_rejects_a_manifest_missing_required_keys(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required keys"):
            bundle.BundleManifest.from_json(json.dumps({"bundle_uuid": "x"}))

    def test_rejects_a_serving_artifact_that_is_not_parquet(self) -> None:
        payload = json.loads(_manifest().to_json())
        payload["artifacts"][bundle.SID_TO_ITEMS_ARTIFACT]["save_type"] = "odps"
        with self.assertRaisesRegex(ValueError, "serving set is always parquet"):
            bundle.BundleManifest.from_json(json.dumps(payload))


if __name__ == "__main__":
    unittest.main()
