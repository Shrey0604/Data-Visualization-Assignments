"""Build the captioned Task 2 demo clip from rendered figures."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from imageio_ffmpeg import get_ffmpeg_exe
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont, ImageOps

TASK = Path(__file__).resolve().parents[1]
IMAGES = TASK.parent / "images/task2"
SIZE = (1600, 900)
SCENES = [
    (12, "What engagement profiles recur across top posts?", "task2_workflow.png",
     "49,266 posts across 50 subreddits. We compare absolute engagement with engagement relative to each subreddit’s top-post list."),
    (18, "Three profiles distinguish two higher-comment modes", "task2_F2_model_and_pca.png",
     "We fit on four scaled features. Two and three clusters have similar silhouettes. Three reveals a discussion-heavy, lower-consensus group alongside a high-spread group."),
    (18, "Subreddit baselines drive the feedback decision", "task2_F1_feature_evidence.png",
     "87.6% of log-score variation is between subreddit means. We subtract community medians on all four transformed features and rescale. The share falls to 6.7%."),
    (17, "Subreddits spread across the centered profiles", "task2_F3_composition.png",
     "99.5% of r/memes posts start in A2. After centering, 53.2% are in B1, 17.9% in B2 and 28.8% in B3. Subreddit AMI falls from 0.180 to 0.006."),
    (21, "Similar comment counts, different engagement", "task2_F4_profiles_and_changes.png",
     "B2 and B3 have about 1,700 median comments and differ in relative spread and consensus. r/memes post jnwxws scores 195,197, has 795 comments, and moves from A2 to B1."),
    (16, "The new features answer a relative question", "task2_A3_sensitivity.png",
     "Silhouette is 0.314 in absolute space and 0.231 in centered space. Membership depends on crossposts. Both fits use observed comments, so the labels would leak the prediction target."),
]


def wrap(text, font, width):
    lines = [""]
    for word in text.split():
        next_line = " ".join([lines[-1], word]).strip()
        if font.getlength(next_line) > width:
            lines.append(word)
        else:
            lines[-1] = next_line
    return "\n".join(lines)


def render_card(title, figure, caption, output):
    frame = Image.new("RGB", SIZE, "#f3f5f6")
    draw = ImageDraw.Draw(frame)
    ink = "#1b2a38"
    header = ImageFont.truetype(findfont("DejaVu Sans:bold"), 45)
    label = ImageFont.truetype(findfont("DejaVu Sans:bold"), 23)
    body = ImageFont.truetype(findfont("DejaVu Sans"), 30)
    draw.text((60, 32), "DAS732 A3   /   TASK 2", fill="#136971", font=label)
    draw.text((60, 73), title, fill=ink, font=header)
    draw.rectangle((60, 140, 1540, 735), fill="#ffffff")
    with Image.open(IMAGES / figure) as source:
        fitted = ImageOps.contain(source.convert("RGB"), (1450, 570))
    frame.paste(fitted, ((SIZE[0] - fitted.width) // 2, 140 + (595 - fitted.height) // 2))
    draw.multiline_text((60, 768), wrap(caption, body, 1480), font=body, fill=ink, spacing=8)
    frame.save(output)


def main():
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        manifest = []
        for i, (duration, title, figure, caption) in enumerate(SCENES):
            card = f"card{i}.png"
            render_card(title, figure, caption, work / card)
            manifest.extend([f"file {card}", f"duration {duration}"])
        manifest.append(f"file card{len(SCENES) - 1}.png")
        (work / "cards.txt").write_text("\n".join(manifest) + "\n", encoding="utf-8")
        subprocess.run([
            get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "concat", "-safe", "1", "-i", "cards.txt", "-t", str(sum(s[0] for s in SCENES)),
            "-r", "15", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(TASK / "demo/task2_demo.mp4"),
        ], cwd=work, check=True)


if __name__ == "__main__":
    main()
