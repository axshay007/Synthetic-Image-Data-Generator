import asyncio
import io
import zipfile
import unittest
from PIL import Image, ImageDraw
from starlette.datastructures import UploadFile

import app as web_app


def _make_png_bytes(bg, fg):
    img = Image.new("RGB", (96, 96), bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse([20, 28, 76, 68], fill=fg)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestWebApp(unittest.TestCase):
    def test_status_and_session_lifecycle(self):
        status = web_app.api_status()
        self.assertIn("gan_available", status)
        self.assertIn("hybrid", status["modes"])

        session = web_app.create_session()
        sid = session["session_id"]
        self.assertEqual(session["total_seeds"], 0)

        # Upload 3 valid images + 1 invalid file
        uploads = [
            UploadFile(filename=f"s{i}.png", file=io.BytesIO(_make_png_bytes((210, 170, 140), (120 + i * 10, 35, 35))))
            for i in range(3)
        ]
        uploads.append(UploadFile(filename="bad.txt", file=io.BytesIO(b"nope")))

        up_res = asyncio.run(web_app.upload_seeds(sid, class_name="injury", files=uploads))
        self.assertEqual(up_res["uploaded_count"], 3)
        self.assertEqual(len(up_res["rejected"]), 1)
        self.assertEqual(up_res["total_seeds"], 3)

        # Run generation
        gen_req = web_app.GenerateRequest(
            mode="augment",
            preset="medical_skin",
            target_per_class=6,
            image_size=64,
            min_hash_distance=1,
            min_seed_hash_distance=0,
        )
        gen_res = web_app.generate_dataset(sid, gen_req)
        self.assertEqual(gen_res["total_generated_images"], 6)
        self.assertEqual(len(gen_res["items"]), 6)

        # Download ZIP excluding the first image
        excluded_rel = gen_res["items"][0]["rel_path"]
        resp = web_app.download_zip(
            sid,
            gen_res["run_id"],
            web_app.DownloadRequest(excluded=[excluded_rel]),
        )

        async def _collect():
            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            return b"".join(chunks)

        zip_bytes = asyncio.run(_collect())
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            names = set(zf.namelist())
            self.assertNotIn(excluded_rel, names)
            self.assertIn("manifest.csv", names)
            self.assertIn("summary_report.json", names)
            self.assertIn("contact_sheet.png", names)
            image_entries = [n for n in names if n.endswith(".png") and n != "contact_sheet.png"]
            self.assertEqual(len(image_entries), 5)

        # Clean up session seeds
        cleared = web_app.clear_all_seeds(sid)
        self.assertEqual(cleared["total_seeds"], 0)

    def test_demo_endpoint_loads_two_classes(self):
        session = web_app.create_session()
        sid = session["session_id"]
        demo = web_app.load_demo_seeds(sid)
        class_names = {c["class_name"] for c in demo["classes"]}
        self.assertEqual(class_names, {"injury", "fungal_infection"})
        self.assertEqual(demo["total_seeds"], 20)

    def test_studio_mode_local_vs_server_metrics(self):
        session = web_app.create_session()
        sid = session["session_id"]
        web_app.load_demo_seeds(sid)
        req = web_app.GenerateRequest(
            mode="realistic",
            preset="photoreal_medical",
            target_per_class=2,
            image_size=64,
            min_hash_distance=1,
            min_seed_hash_distance=0,
        )

        orig_mode = web_app.STUDIO_MODE
        try:
            web_app.STUDIO_MODE = "local"
            local_res = web_app.generate_dataset(sid, req)
            self.assertIn("resource_metrics", local_res)
            self.assertIn("peak_memory_mb", local_res["resource_metrics"])
            self.assertIn("avg_latency_ms", local_res["resource_metrics"])
            self.assertIn("evaluation_summary", local_res)

            web_app.STUDIO_MODE = "server"
            server_res = web_app.generate_dataset(sid, req)
            self.assertNotIn("resource_metrics", server_res)
            self.assertIn("throughput_img_per_sec", server_res)
            self.assertIn("evaluation_summary", server_res)
        finally:
            web_app.STUDIO_MODE = orig_mode


if __name__ == "__main__":
    unittest.main()
