"""Local command-line entry point for images and audio/video."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Cursewash — Russian profanity censor")
    sub = parser.add_subparsers(dest='kind', required=True)
    image = sub.add_parser('image', help='Censor text on a still image')
    image.add_argument('source', type=Path)
    image.add_argument('destination', type=Path)
    image.add_argument('--mode', choices=('rewrite', 'blur'), default='rewrite')
    image.add_argument('--level', choices=('standard', 'extended'), default='standard')
    audio = sub.add_parser('audio', help='Censor speech in audio or MP4 video')
    audio.add_argument('source', type=Path)
    audio.add_argument('destination', type=Path)
    audio.add_argument('--level', choices=('standard', 'extended'), default='standard')
    args = parser.parse_args()
    from russian_profanity import use_profanity_level
    with use_profanity_level(args.level):
        return process(args, parser)


def process(args, parser):
    if args.kind == 'image':
        if args.destination.exists():
            parser.error('Destination already exists')
        if args.mode == 'rewrite':
            from rewrite_pipeline import censor_and_rewrite, unresolved_rewrite_count
            report = censor_and_rewrite(args.source, args.destination)
            remaining = unresolved_rewrite_count(report)
            print(f"Detected: {len(report.get('censored', []))}; rewritten: {len(report.get('rewritten', []))}")
            if remaining:
                print(f"{remaining} detected region(s) were blurred after replacement could not be verified.")
                return 2
        else:
            from image_censor import censor_image
            report = censor_image(args.source, args.destination, line_aware=True)
            print(f"Detected regions: {len(report.get('censored', []))}")
    else:
        from audio_censor import censor_audio
        intervals, _ = censor_audio(args.source, args.destination)
        print(f"Censored speech intervals: {len(intervals)}")
    print(args.destination)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
