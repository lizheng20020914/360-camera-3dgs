from contextlib import closing
from pathlib import Path
import sqlite3
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline360 import Pipeline360, iter_matching_pairs, read_cameras, read_images


class Pipeline360Tests(unittest.TestCase):
    def test_local_pairs_do_not_cross_lenses_or_clips(self):
        with tempfile.TemporaryDirectory() as directory:
            p = object.__new__(Pipeline360)
            p.root, p.log = Path(directory), lambda _: None
            p.args = SimpleNamespace(temporal_window=5, cross_window=1, no_cross_video=True)
            p.manifest = {'videos': [{'id': 'a'}, {'id': 'b'}], 'images': []}
            for video in ('a', 'b'):
                for lens in (0, 1):
                    for frame in range(25):
                        p.manifest['images'].append({'name': f'lens{lens}/{video}/{frame:06d}.jpg',
                                                    'video': video, 'lens': lens, 'frame': frame})
            p.pairs()
            pairs = [tuple(line.split()) for line in (p.root / 'pairs.txt').read_text().splitlines()]
            self.assertEqual(len(pairs), 440)
            self.assertEqual(len(set(pairs)), len(pairs))
            index = {r['name']: r for r in p.manifest['images']}
            for a, b in pairs:
                x, y = index[a], index[b]
                self.assertEqual((x['video'], x['lens']), (y['video'], y['lens']))
                self.assertTrue(1 <= y['frame'] - x['frame'] <= 5)
            self.assertIn(('lens0/a/000000.jpg', 'lens0/a/000005.jpg'), pairs)
            self.assertNotIn(('lens0/a/000000.jpg', 'lens0/a/000006.jpg'), pairs)

    @staticmethod
    def synced_manifest(first_count=25, second_count=25):
        return {'fps': 1, 'videos': [{'id': 'mid'}, {'id': 'high'}], 'images': [
            {'name': f'lens{lens}/{video}/{frame:06d}.jpg', 'video': video,
             'lens': lens, 'frame': frame, 'time_seconds': frame}
            for video, count in [('mid', first_count), ('high', second_count)]
            for lens in (0, 1) for frame in range(count)]}

    def test_synchronized_cross_height_pairs_include_all_lens_combinations(self):
        manifest = self.synced_manifest()
        pairs = list(iter_matching_pairs(manifest))
        edges = {tuple(sorted((a, b))) for a, b, _ in pairs}
        self.assertEqual(len(pairs), 732)
        self.assertEqual(len(edges), len(pairs))
        index = {rec['name']: rec for rec in manifest['images']}
        for a, b, kind in pairs:
            left, right = index[a], index[b]
            delta = abs(left['time_seconds'] - right['time_seconds'])
            if kind == 'cross_video':
                self.assertNotEqual(left['video'], right['video'])
                self.assertLessEqual(delta, 1)
            else:
                self.assertEqual((left['video'], left['lens']), (right['video'], right['lens']))
                self.assertTrue(1 <= delta <= 5)
        for lens_a in (0, 1):
            for lens_b in (0, 1):
                for frame in (4, 5, 6):
                    edge = tuple(sorted((f'lens{lens_a}/mid/000005.jpg', f'lens{lens_b}/high/{frame:06d}.jpg')))
                    self.assertIn(edge, edges)
                self.assertNotIn(tuple(sorted((f'lens{lens_a}/mid/000005.jpg', f'lens{lens_b}/high/000007.jpg'))), edges)
        self.assertNotIn(tuple(sorted(('lens0/mid/000005.jpg', 'lens1/mid/000005.jpg'))), edges)

    def test_unequal_clip_lengths_and_zero_cross_window(self):
        self.assertEqual(len(list(iter_matching_pairs(self.synced_manifest(3, 2)))), 28)
        pairs = list(iter_matching_pairs(self.synced_manifest(2, 2), cross_window=0))
        self.assertEqual(sum(kind == 'cross_video' for _, _, kind in pairs), 8)
        # Relative timestamps, not just equal frame numbers, determine cross-height matching.
        manifest = self.synced_manifest(2, 2)
        for rec in manifest['images']:
            if rec['video'] == 'high':
                rec['time_seconds'] += 20
        self.assertFalse(any(kind == 'cross_video' for _, _, kind in iter_matching_pairs(manifest)))

    def test_full_mid_high_expected_pair_counts(self):
        pairs = list(iter_matching_pairs(self.synced_manifest(612, 612)))
        self.assertEqual(sum(kind == 'temporal' for _, _, kind in pairs), 12180)
        self.assertEqual(sum(kind == 'cross_video' for _, _, kind in pairs), 7336)
        self.assertEqual(len(pairs), 19516)
        self.assertEqual(len({tuple(sorted((a, b))) for a, b, _ in pairs}), 19516)

    def test_resume_preserves_one_intrinsic_group_and_trivial_rigs(self):
        with tempfile.TemporaryDirectory() as directory:
            p = object.__new__(Pipeline360)
            p.root = Path(directory)
            (p.root / 'outputs').mkdir()
            database = p.root / 'outputs' / 'database.db'
            with closing(sqlite3.connect(database)) as db, db:
                db.executescript('''
                    CREATE TABLE images(image_id INTEGER,name TEXT,camera_id INTEGER);
                    CREATE TABLE rigs(rig_id INTEGER,ref_sensor_id INTEGER,ref_sensor_type INTEGER);
                    CREATE TABLE frames(frame_id INTEGER,rig_id INTEGER);
                    CREATE TABLE frame_data(frame_id INTEGER,data_id INTEGER,sensor_id INTEGER,sensor_type INTEGER);
                    INSERT INTO images VALUES(1,'lens0/a/0.jpg',1),(2,'lens0/a/1.jpg',2),(3,'lens1/a/0.jpg',3);
                    INSERT INTO rigs VALUES(10,1,0),(11,2,0),(12,3,0);
                    INSERT INTO frames VALUES(100,10),(101,11),(102,12);
                    INSERT INTO frame_data VALUES(100,1,1,0),(101,2,2,0),(102,3,3,0);
                ''')
            self.assertEqual(p.resume_camera('lens0/a'), 1)
            with closing(sqlite3.connect(database)) as db:
                self.assertEqual(list(db.execute('SELECT camera_id FROM images ORDER BY image_id')), [(1,), (1,), (3,)])
                self.assertEqual(db.execute('SELECT rig_id FROM frames WHERE frame_id=101').fetchone()[0], 10)
                self.assertEqual(db.execute('SELECT sensor_id FROM frame_data WHERE data_id=2').fetchone()[0], 1)
            self.assertIsNone(p.resume_camera('lens0/b'))

    def test_colmap_binary_camera_and_pose_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            cameras = Path(directory) / 'cameras.bin'
            params = (1222., 1223., 1920., 1920., .01, -.01, 0., 0.)
            cameras.write_bytes(struct.pack('<QiiQQ8d', 1, 7, 5, 3840, 3840, *params))
            self.assertEqual(read_cameras(cameras)[7]['params'], list(params))
            data = bytearray(struct.pack('<Q', 2))
            for iid, name in ((1, 'lens0/a/0.jpg'), (2, 'lens1/a/0.jpg')):
                data.extend(struct.pack('<idddddddi', iid, 1., 0., 0., 0., 1., 2., 3., 7))
                data.extend(name.encode() + b'\0' + struct.pack('<Q', 2))
                data.extend(struct.pack('<ddqddq', 10., 20., 42, 30., 40., -1))
            images = Path(directory) / 'images.bin'
            images.write_bytes(data)
            result = read_images(images)
            self.assertEqual(result[2]['name'], 'lens1/a/0.jpg')
            self.assertEqual(result[1]['qvec_wxyz'], [1., 0., 0., 0.])
            self.assertEqual(result[1]['tvec'], [1., 2., 3.])


if __name__ == '__main__':
    unittest.main()
