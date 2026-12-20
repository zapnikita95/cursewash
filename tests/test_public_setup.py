import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from audio_censor import intervals_from_segments
from rewrite_policy import guarded_model_replacement
from russian_profanity import profanity_spans
from usage_store import UsageStore
from scribe_client import _key


class PublicSetupTests(unittest.TestCase):
    def test_api_key_from_environment(self):
        with patch.dict(os.environ, {'OPENROUTER_API_KEY': 'example-key'}):
            self.assertEqual(_key(), 'example-key')

    def test_contextual_replacement_without_model(self):
        unavailable = lambda *a, **k: {'status': 'hold', 'reasons': ['model_unavailable']}
        for source, target in [('ты идёшь нахуй', 'нахуй'), ('он отпиздил его', 'отпиздил'),
                               ('это полная хуйня', 'хуйня'), ('Ёбать ты молодец', 'Ёбать'), ('рассказ бывалого пиздабола', 'пиздабола')]:
            with self.subTest(source=source):
                result = guarded_model_replacement(source, target, proposer=unavailable, allow_fallback=True)
                self.assertIsNotNone(result)
                self.assertFalse(profanity_spans(result['replacement']))

    def test_unreadable_context(self):
        from rewrite_pipeline import _unreadable_ocr_context
        self.assertTrue(_unreadable_ocr_context({'text':'Ебалиь.','context':'Ебалиь или был пл цливвллль','source_confidence':0.0}))
        self.assertFalse(_unreadable_ocr_context({'text':'Ёбать','context':'Ёбать ты молодец','source_confidence':0.0}))

    def test_audio_timestamps(self):
        segments = [SimpleNamespace(words=[
            SimpleNamespace(word='привет', start=0, end=0.3),
            SimpleNamespace(word='бля', start=0.5, end=0.7)])]
        intervals, counts = intervals_from_segments(segments)
        self.assertEqual(len(intervals), 1)
        self.assertAlmostEqual(intervals[0][0], 0.38)
        self.assertEqual(counts, {'бля': 1})

    def test_owner_quota_and_stats(self):
        with tempfile.TemporaryDirectory() as folder:
            store = UsageStore(Path(folder) / 'usage.sqlite3', 1)
            self.assertTrue(store.observe(1, 'owner')['unlimited'])
            self.assertFalse(store.observe(2, 'visitor')['unlimited'])
            self.assertEqual(len(store.users_summary()), 2)


if __name__ == '__main__':
    unittest.main()
