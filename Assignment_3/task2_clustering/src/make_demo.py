"""Build the captioned Task 2 demo clip from rendered figures."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from imageio_ffmpeg import get_ffmpeg_exe
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont, ImageOps

TASK = Path(__file__).resolve().parents[1]
IMAGES = TASK / "images"
SIZE = (1600, 900)
SCENES = [
    (12, "What engagement profiles recur across top posts?", "task2_workflow.png",
     "49,266 posts across 50 subreddits. We compare absolute engagement with engagement relative to each subreddit’s own top-post list."),
    (16, "Iteration 1: three absolute profiles", "task2_F2_model_and_pca.png",
     "K-means on four scaled features: score, comments, upvote ratio, crossposts. k=3 separates a lower-volume, a high-score high-spread and a discussion-heavy group."),
    (16, "Feedback: the clusters sort communities", "task2_F1_feature_evidence.png",
     "87.6% of log-score variation is between subreddits. We subtract each subreddit’s median on every feature, rescale and refit."),
    (14, "Centering does what it was built to do", "task2_F3_composition.png",
     "r/memes goes from 99.5% in one cluster to a three-way split. Subreddit AMI falls from 0.180 to 0.006. That confirms the transform; it is not the finding."),
    (20, "Same comment counts, different reasons", "task2_F4_profiles_and_changes.png",
     "B2 and B3 both have about 1,700 median comments. B2 is contested: more comments and a much lower upvote ratio than its community. B3 is widely shared: higher score, comments and crossposts."),
    (20, "Post-age check: crossposting arrived in 2017", "task2_F5_time_check.png",
     "B2 held 61% of pre-2018 posts. With baselines per subreddit and period, the contested profile survives (upvote ratio −1.63 z) but its low spread was an old-post effect."),
    (12, "Validation and limits", "task2_A3_sensitivity.png",
     "Silhouette 0.31 absolute, 0.23 centered: overlapping regions, not sharp types. Labels use observed comments, so they would leak Task 3’s target."),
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
