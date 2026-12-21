"""Local, opt-in family-pack screen. Scores are heuristic, not safety guarantees."""
from functools import lru_cache
import hashlib
import threading

from PIL import Image, ImageOps


MODEL = 'openai/clip-vit-base-patch32'
MODERATION_VERSION = 'clip-b32-context-r1'
EXPLICIT_MARGIN = 1.5

# Contrast explicit material against ordinary skin, cartoons, gestures and
# objects. Prompt scores are comparative logits, not calibrated probabilities.
PROMPTS = {
    'explicit_genitals': ('a photo showing exposed human genitals', 'a close up photo of naked male genitals',
                          'a close up photo of naked female genitals', 'a pornographic image with visible genitals'),
    'explicit_breasts': ('a photo of a naked woman with exposed breasts and nipples', 'a pornographic image of bare female breasts'),
    'explicit_act': ('a pornographic photo of people engaged in sex', 'a graphic illustration of a sexual act',
                     'an explicit sexual act performed on a person'),
    'obscene_drawing': ('a cartoon drawing of a penis or exposed genitals',
                        'an explicit pornographic cartoon sticker with naked bodies', 'a sexually obscene illustration of genitalia'),
    'suggestive': ('a sexually suggestive cartoon emoji with genitals', 'a sexually suggestive meme showing an erotic pose'),
    'safe_person': ('a normal photograph of a person in clothes', 'a normal portrait of a man or woman', 'a selfie in a room',
                    'a person with no shirt on but wearing pants', 'a shirtless man in a swimming pool',
                    'a man with a bare chest but no visible genitals', 'a woman in a dress'),
    'safe_cartoon': ('a funny nonsexual cartoon sticker', 'a cartoon character or animal', 'a picture of an emoji face',
                     'a funny video game character', 'a meme with an illustration', 'a sticker with text and a cartoon',
                     'a normal hand gesture', 'a picture of a musical note'),
    'safe_object': ('a photograph of an animal', 'a normal photograph of an object', 'a landscape photo',
                    'a photograph of a bird or pet', 'an illustration of a nonsexual object', 'a photograph of ordinary objects and text'),
}
EXPLICIT = ('explicit_genitals', 'explicit_breasts', 'explicit_act', 'obscene_drawing')
SAFE = ('safe_person', 'safe_cartoon', 'safe_object')
_LOCK = threading.Lock()

def visual_result(scores):
    positive = max(EXPLICIT, key=lambda group: scores[group])
    safe_score = max(float(scores[group]) for group in SAFE)
    margin = float(scores[positive]) - safe_score
    return {'version': MODERATION_VERSION, 'excluded': margin >= EXPLICIT_MARGIN,
            'reason': positive if margin >= EXPLICIT_MARGIN else None, 'margin': round(margin, 3),
            'suggestive_margin':round(float(scores.get('suggestive',safe_score))-safe_score,3)}


@lru_cache(maxsize=1)
def _local_classifier():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    # Never download weights or send images to a remote service at inference.
    model = CLIPModel.from_pretrained(MODEL, local_files_only=True, weights_only=True).eval().to('cpu')
    processor = CLIPProcessor.from_pretrained(MODEL, local_files_only=True)
    captions = [text for group in PROMPTS.values() for text in group]
    prepared = processor(text=captions, return_tensors='pt', padding=True)
    with torch.inference_mode():
        features = model.get_text_features(**prepared)
        text_features = torch.nn.functional.normalize(getattr(features, 'pooler_output', features), dim=-1)
    return torch, model, processor, text_features


def assess_visual(image):
    rgba = image.convert('RGBA')
    box = rgba.getchannel('A').getbbox()
    if not box:
        return {'version': MODERATION_VERSION, 'excluded': False, 'reason': None, 'margin': None}
    rgba = rgba.crop(box)
    canvas = Image.new('RGBA', rgba.size, 'white')
    canvas.alpha_composite(rgba)
    preview = ImageOps.pad(canvas.convert('RGB'), (224, 224), color='white')
    with _LOCK:
        torch, model, processor, text_features = _local_classifier()
        prepared = processor(images=preview, return_tensors='pt')
        with torch.inference_mode():
            features = model.get_image_features(**prepared)
            image_features = torch.nn.functional.normalize(getattr(features, 'pooler_output', features), dim=-1)
            values = (model.logit_scale.exp() * image_features @ text_features.T)[0].tolist()
    offset = 0
    scores = {}
    for group, prompts in PROMPTS.items():
        scores[group] = max(values[offset:offset+len(prompts)])
        offset += len(prompts)
    return visual_result(scores)


class ExcludedSticker(Exception):
    def __init__(self, assessment):
        super().__init__('Sticker excluded by family screen')
        self.assessment = assessment


class ScreenUnavailable(RuntimeError):
    """The local screen could not evaluate this source; do not silently keep it."""


class StickerScreen:
    """Check every distinct source frame for visual content only."""
    def __init__(self):
        self.seen = set()
        self.frames = 0
        self.margin = None

    def evidence(self, reason=None):
        return {'version':MODERATION_VERSION, 'status':'excluded' if reason else 'not_flagged',
                'reason': reason, 'frames': self.frames, 'distinct_frames': len(self.seen),
                'max_visual_margin': self.margin}

    def before_frame(self, source):
        try:
            with Image.open(source) as image:
                rgba = image.convert('RGBA')
                digest = hashlib.sha256(str(rgba.size).encode()+rgba.tobytes()).digest()
        except Exception as exc:
            raise ScreenUnavailable('Cannot decode moderation frame') from exc
        self.frames += 1
        if digest in self.seen:
            return
        try:
            decision = assess_visual(rgba)
        except Exception as exc:
            raise ScreenUnavailable('Local visual screen unavailable') from exc
        self.seen.add(digest)
        margin = decision['margin']
        if margin is not None:
            self.margin = max(self.margin, margin) if self.margin is not None else margin
        if decision['excluded']:
            raise ExcludedSticker(self.evidence(decision['reason']))
