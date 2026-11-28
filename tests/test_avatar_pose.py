from dataclasses import asdict, replace
import itertools
import json
from pathlib import Path
import tempfile
import unittest

from photo_assistant.avatar.frames import AvatarFrames
from photo_assistant.avatar.pose import (
    AvatarPose, PoseCatalog, SPRITE_OPTIONS, SpriteEntry, WHITE_DRAGON_CATALOG,
    load_pose_catalog,
)


class AvatarPoseTests(unittest.TestCase):
    def test_every_advertised_combination_decodes_with_its_ground_point(self):
        frames = AvatarFrames(WHITE_DRAGON_CATALOG)
        self.addCleanup(frames.close)
        catalog = frames.catalog
        self.assertEqual(catalog.default_pose, catalog.entry_pose)
        self.assertEqual(catalog.entry_pose, AvatarPose(torso="半身歪斜向右"))
        for pose in catalog.entries:
            self.assertEqual(catalog.select(asdict(pose)), pose)
            pixels = frames.frame(pose)
            self.assertIs(pixels, frames.frame(pose))
            self.assertEqual(pixels.shape[2], 4)
            self.assertGreater(pixels[:, :, 3].max(), 0)
            self.assertGreater(catalog.entry(pose).standing_height_px, 0)
        sitting = replace(catalog.standing_pose, legs="坐着")
        self.assertIsNotNone(catalog.entry(sitting).seat_contact_px)

    def test_fields_are_mandatory_and_values_are_closed(self):
        catalog = load_pose_catalog(WHITE_DRAGON_CATALOG)
        for invalid in ({}, {"face": "微笑"}, {**asdict(AvatarPose()), "mood": "开心"},
                        {**asdict(AvatarPose()), "hand": "挥手"}):
            with self.assertRaises(ValueError):
                catalog.select(invalid)

    def test_hop_art_uses_screen_direction_and_a_common_foot_baseline(self):
        frames = AvatarFrames(WHITE_DRAGON_CATALOG)
        self.addCleanup(frames.close)
        for direction in ("left", "right"):
            with self.subTest(direction=direction):
                art, pixels = frames.hop_frame(direction)
                self.assertIs(pixels, frames.hop_frame(direction)[1])
                self.assertEqual(art.path.name, f"teleport-hop-{direction}.png")
                self.assertNotIn(art, frames.catalog.entries.values())
                # The extended leading shoe is the lowest on each drawing.
                rows, cols = (pixels[:, :, 3] > 180).nonzero()
                lowest = max(rows)
                self.assertLessEqual(abs(lowest - art.anchor_px[1]), 2)
                toe_x = cols[rows >= lowest - 5].mean()
                self.assertEqual(toe_x < art.anchor_px[0], direction == "left")

    def test_wall_contact_points_match_the_available_wall_poses(self):
        frames = AvatarFrames(WHITE_DRAGON_CATALOG)
        self.addCleanup(frames.close)
        dragon = frames.catalog
        self.assertEqual(dragon.describe().splitlines(), [pose.command() for pose in dragon.entries])
        self.assertEqual(dragon.standing_pose.arm, "自然下垂")
        standing_only = PoseCatalog({dragon.standing_pose: dragon.entry(dragon.standing_pose)})
        for arm, filename, side in (("左手扶墙", "wall-brace.png", 1), ("右手扶墙", "wall-brace-left.png", -1)):
            with self.subTest(arm=arm):
                wall_pose = AvatarPose(arm=arm)
                self.assertEqual(dragon.select(asdict(wall_pose)), wall_pose)
                entry = dragon.entry(wall_pose)
                self.assertEqual(entry.path.name, filename)
                x, y = map(int, entry.wall_contact_px)
                self.assertGreater((x - entry.anchor_px[0]) * side, 0)
                self.assertLess(y, entry.anchor_px[1])
                alpha = frames.frame(wall_pose)[:, :, 3]
                self.assertGreater(alpha[y, x], 220)
                self.assertLess(alpha[y, x + 4 * side], 32)
                self.assertNotIn(arm, standing_only.describe())
                with self.assertRaises(ValueError):
                    standing_only.select(asdict(wall_pose))

    def test_white_dragon_standing_expressions_share_the_base_geometry(self):
        frames = AvatarFrames(WHITE_DRAGON_CATALOG)
        self.addCleanup(frames.close)
        catalog = frames.catalog
        base = AvatarPose(face="高冷表情")
        self.assertEqual(catalog.standing_pose, base)
        base_art = catalog.entry(base)
        base_pixels = frames.frame(base)
        chin_y = int(base_art.face_box_px[3])
        for face in ("微笑", "龇牙笑", "害羞", "惊讶", "思考", "难过", "鼓脸小生气"):
            with self.subTest(face=face):
                pose = replace(base, face=face)
                self.assertEqual(catalog.select(asdict(pose)), pose)
                art = catalog.entry(pose)
                self.assertEqual(art.standing_height_px, base_art.standing_height_px)
                self.assertEqual(art.anchor_px, base_art.anchor_px)
                self.assertEqual(art.face_box_px, base_art.face_box_px)
                pixels = frames.frame(pose)
                self.assertEqual(pixels.shape, base_pixels.shape)
                self.assertTrue((pixels[:, :, 3] == base_pixels[:, :, 3]).all())
                # The puffed cheeks extend just below the neutral jawline.
                jaw_y = chin_y + 8 if face == "鼓脸小生气" else chin_y
                self.assertTrue((pixels[jaw_y + 1:] == base_pixels[jaw_y + 1:]).all())
                self.assertTrue((pixels != base_pixels).any())

    def test_plain_seated_pose_covers_standing_faces_and_preserves_seat_geometry(self):
        frames = AvatarFrames(WHITE_DRAGON_CATALOG)
        self.addCleanup(frames.close)
        catalog = frames.catalog
        neutral = AvatarPose(face="高冷表情", legs="坐着")
        seated = {p.face: p for p in catalog.entries if replace(p, face=neutral.face) == neutral}
        self.assertEqual(set(seated), {p.face for p in catalog.entries if p.legs == "站着"})
        original = frames.frame(neutral)
        original_art = catalog.entry(neutral)
        for face, pose in seated.items():
            with self.subTest(face=face):
                art = catalog.entry(pose)
                self.assertEqual(replace(art, path=original_art.path), original_art)
                pixels = frames.frame(pose)
                self.assertEqual(pixels.shape, original.shape)
                self.assertTrue((pixels[:, :, 3] == original[:, :, 3]).all())
                self.assertTrue((pixels[390:] == original[390:]).all())
                if pose != neutral:
                    self.assertTrue((pixels != original).any())

    def test_sparse_entry_prefers_available_leaning_pose_in_priority_order(self):
        entry = SpriteEntry(Path("sample.png"), 400, (80, 400))
        ideal = AvatarPose(torso="半身歪斜向右")
        poses = [AvatarPose(), replace(ideal, legs="坐着"), replace(ideal, hand="比耶"),
                 replace(ideal, arm="背在身后"), replace(ideal, face="高冷表情"), ideal]
        entries = {}
        for pose in poses:
            entries[pose] = entry
            self.assertEqual(PoseCatalog(entries).entry_pose, pose)
        # Equivalent leaning poses keep manifest order.
        other_face = replace(ideal, face="龇牙笑")
        self.assertEqual(PoseCatalog({poses[-2]: entry, other_face: entry}).entry_pose, poses[-2])

    def test_compact_menu_expands_to_exactly_the_available_combinations(self):
        entry = SpriteEntry(Path("sample.png"), 400, (80, 400))
        poses = [AvatarPose(*values) for values in itertools.product(*SPRITE_OPTIONS.values())]
        entries = {pose: entry for pose in poses if pose.legs == "蹲下" or pose.hand == "比耶"}
        menu = PoseCatalog(entries).describe()
        advertised = set()
        for line in menu.splitlines():
            terms = line.split(" | ")
            if len(terms) == 5 and terms[0] == "*":
                choices = [options if term == "*" else term.split("/")
                           for term, options in zip(terms, SPRITE_OPTIONS.values())]
                advertised.update(AvatarPose(*values) for values in itertools.product(*choices))
        self.assertEqual(advertised, set(entries))

    def test_custom_sparse_catalog_defaults_to_first_entry_and_checks_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "catalog.json"
            pose = AvatarPose(face="高冷表情", legs="坐着")
            row = {"file": "样例.png", "tags": asdict(pose), "standing_height_px": 500, "anchor_px": [2, 10]}
            def write(*rows):
                path.write_text(json.dumps({"sprites": rows}, ensure_ascii=False), encoding="utf8")
            write(row)
            with self.assertRaisesRegex(ValueError, "样例.png"):
                load_pose_catalog(path)
            bundled = load_pose_catalog(WHITE_DRAGON_CATALOG)
            sample = bundled.entry(bundled.default_pose).path
            (folder / row["file"]).write_bytes(sample.read_bytes())
            catalog = load_pose_catalog(path)
            self.assertEqual(catalog.default_pose, pose)
            self.assertEqual(catalog.entry_pose, pose)
            self.assertIn(pose.command(), catalog.describe())
            self.assertNotIn(AvatarPose().command(), catalog.describe())
            with self.assertRaisesRegex(ValueError, "没有此立绘组合"):
                catalog.select(asdict(AvatarPose()))
            frames = AvatarFrames(path)
            self.addCleanup(frames.close)
            self.assertIsNone(frames.hop_frame("left"))
            (folder / row["file"]).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "无法读取立绘"):
                frames.frame(pose)
            (folder / row["file"]).write_bytes(sample.read_bytes())
            self.assertEqual(frames.frame(pose).shape[2], 4)
            for rows in ((row, row), ({**row, "standing_height_px": 0},), ({**row, "anchor_px": [1, -3]},),
                         ({**row, "wall_contact_px": [99999, 0]},), ({**row, "wall_contact_px": [2]},),
                         ({**row, "file": "../outside.png"},), ()):
                write(*rows)
                with self.assertRaises(ValueError):
                    load_pose_catalog(path)


if __name__ == "__main__":
    unittest.main()
