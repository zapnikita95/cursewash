import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

import line_ocr as ocr
from russian_profanity import is_profanity


def polygon(x, y, width, height):
    return [[x, y], [x+width, y], [x+width, y+height], [x, y+height]]


def units(text, x=10, y=15, glyph_width=12):
    boxes = []
    for ch in text:
        if ch.isspace():
            x += 7
            continue
        boxes.append((ch, .95, polygon(x, y, glyph_width, 22)))
        x += glyph_width
    return boxes


def sample(text, text_units=None, *, confidence=.95):
    width = max(500, len(text)*14+20)
    return ocr._make_line(text, polygon(8, 12, width-16, 32), confidence,
                          units(text) if text_units is None else text_units,
                          width, 300, 1, 1, 'fake')


class LineOCRTest(unittest.TestCase):
    def test_joined_imperative_preserves_clean_verb_and_all_glyphs(self):
        from line_semantic import plan_edits
        row=sample('Отойдинахуй')
        self.assertEqual([(w['text'],w['profane']) for w in row['words']],
                         [('Отойди',False),('нахуй',True)])
        result=plan_edits([row],allow_model=False)[0]
        self.assertEqual(result['expected'],'Отойди уже')
        self.assertEqual(result['edits'][0]['start'],6)

    def test_complete_verbs_survive_internal_gaps_and_mixed_glyphs(self):
        from line_semantic import plan_edits
        for text, spaced, raw, normalized, expected in (
            ('Ага, ебланите', 'Ага, ебл аните', 'ебланите', 'ебланите', 'Ага, филоните'),
            ('МАТЧА ЛАТТЕ ХУЯRИТЬ', 'МАТЧА ЛАТТЕ ХУЯRИТЬ', 'ХУЯRИТЬ', 'хуярить',
             'МАТЧА ЛАТТЕ ПОПИВАТЬ'),
        ):
            with self.subTest(text=text):
                row=sample(text, units(spaced))
                word,=[w for w in row['words'] if w['profane']]
                self.assertEqual((word['text'],word['normalized']),(raw,normalized))
                self.assertEqual((word['start'],word['end']),(text.index(raw),len(text)))
                result=plan_edits([row],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
        for text in ('ЛАТТЕ RАФ', 'RUBY', 'Белая сука кормила щенков'):
            self.assertFalse(any(w['profane'] for w in sample(text)['words']))
            self.assertFalse(is_profanity(text))

    def test_decorative_cyrillic_initial_needs_two_direct_reads_and_independent_suffix(self):
        source=Image.new('RGB',(500,300),'pink')
        for alias in ('Тиздец','Лиздец'):
            line=sample(alias,confidence=.70)
            reads=[('Пиздец',.82),('Лиздец',.64),('Пиздец',.71),('Тиздец',.58)]
            with patch.object(ocr,'recognize_crop',side_effect=reads):
                result=ocr._cursive_caption_recheck(line,source)
            word=result['words'][0]
            self.assertTrue(word['profane'])
            self.assertEqual(word['normalized'],'пиздец')
            self.assertEqual(result['text'],alias)
            for key in ('text','start','end','box'):
                self.assertEqual(word[key],line['words'][0][key])
        line=sample('Лиздец',confidence=.70)
        with patch.object(ocr,'recognize_crop',return_value=('Лиздец',.85)):
            self.assertIs(ocr._cursive_caption_recheck(line,source),line)
        with patch.object(ocr,'recognize_crop',side_effect=[('Пиздец',.88),('Лиздец',.64)]+[('Лиздец',.67)]*12):
            self.assertIs(ocr._cursive_caption_recheck(line,source),line)
        reads=[('Пиздец',.80),('Лизать',.71)]*7
        with patch.object(ocr,'recognize_crop',side_effect=reads), \
             patch('image_censor.tesseract_ocr',return_value=[{'text':'Лизать','confidence':.90}]):
            self.assertIs(ocr._cursive_caption_recheck(line,source),line)
        clean=sample('Лизать',confidence=.71)
        with patch.object(ocr,'recognize_crop') as recognize:
            self.assertIs(ocr._cursive_caption_recheck(clean,source),clean)
            recognize.assert_not_called()

    def test_cursive_alias_requires_cyrillic_and_independent_confirmation(self):
        source=Image.new('RGB',(500,300),'white')
        line=sample('nuzgeuo',confidence=.71)
        read=('nuzgeuo',.78)
        with patch.object(ocr,'recognize_crop',return_value=read), \
             patch('image_censor.tesseract_ocr',return_value=[{'text':'пиздец'}]):
            corrected=ocr._cursive_caption_recheck(line,source)
        self.assertEqual(corrected['words'][0]['normalized'],'пиздец')
        self.assertTrue(corrected['words'][0]['profane'])
        self.assertEqual(corrected['words'][0]['box'],line['words'][0]['box'])
        self.assertEqual(corrected['text'],'nuzgeuo')
        with patch.object(ocr,'recognize_crop',return_value=read), \
             patch('image_censor.tesseract_ocr',return_value=[{'text':'письмо'}]):
            self.assertIs(ocr._cursive_caption_recheck(line,source),line)
        clean=sample('therefore',confidence=.70)
        with patch.object(ocr,'recognize_crop') as recognize:
            self.assertIs(ocr._cursive_caption_recheck(clean,source),clean)
            recognize.assert_not_called()

    def test_warm_relief_recovers_confirmed_terminal_and_extends_geometry(self):
        from PIL import ImageDraw
        source=Image.new('RGB',(350,200),(76,37,20))
        draw=ImageDraw.Draw(source)
        for x in (24,62,100,138,196):
            draw.rectangle((x,30,x+25,110),fill=(240,180,120))
        line=ocr._make_line('ШЛЮХ',polygon(20,20,180,105),.75,[],350,200,1,1,'fake')
        with patch.object(ocr,'recognize_crop',return_value=('ШЛЮХИ',.84)):
            result=ocr._warm_caption_recheck(line,source)
        self.assertEqual(result['text'],'ШЛЮХИ')
        self.assertEqual(result['front_ink']['kind'],'display')
        self.assertGreater(result['box'][2],line['box'][2]+15)
        with patch.object(ocr,'recognize_crop',side_effect=lambda *a,language,**k:
                          ('ШЛЮХИ',.84) if language=='cyrillic' else ('СЛОВО',.90)):
            self.assertIs(ocr._warm_caption_recheck(line,source),line)

    def test_stretched_interjection_and_fused_pronouns_keep_all_source_offsets(self):
        from line_semantic import plan_edits
        for original,expected in (('БЛЯЯЯ БРАТАН','БЛИИИН БРАТАН'),
                                  ('ВЫАХУЕЕТЕ','ВЫ ОФИГЕЕТЕ'),
                                  ('ТЫОХУЕЕШЬ','ТЫ ОФИГЕЕШЬ')):
            with self.subTest(original=original):
                line=sample(original)
                plan=plan_edits([line],allow_model=False)[0]
                self.assertEqual(plan['expected'],expected)
                self.assertFalse(plan['unresolved'])
                self.assertTrue(all(original[w['start']:w['end']]==w['text'] for w in line['words']))
        line=sample('ВЫЕБИМЕНЯ')
        self.assertEqual([w['text'] for w in line['words']],['ВЫЕБИ','МЕНЯ'])
        for original in ('БЛЯХА','ВЫЕЗЖАЕТЕ','ВЫБИРАЕТЕ'):
            self.assertFalse(any(w['profane'] for w in sample(original)['words']))

    def test_pronoun_visual_recheck_requires_two_independent_crop_reads(self):
        from line_semantic import plan_edits
        source=Image.new('RGB',(500,300),'white')
        line=sample('но еблет теде',confidence=.80)
        line['uncertain']=True
        line['words'][-1]['confidence']=.82
        good=[{'text':'тебе','confidence':.95}]
        with patch('image_censor.tesseract_ocr',side_effect=[good,good]):
            corrected=ocr._pronoun_visual_recheck(line,source)
        self.assertEqual(corrected['words'][-1]['text'],'теде')
        self.assertEqual(corrected['words'][-1]['normalized'],'тебе')
        self.assertEqual(corrected['words'][-1]['contextual_correction'],'pronoun_visual_consensus')
        self.assertEqual(plan_edits([corrected],allow_model=False)[0]['expected'],'но лицо тебе')
        ambiguous=sample('но еблет теде',confidence=.80)
        ambiguous['uncertain']=True
        ambiguous['words'][-1]['confidence']=.82
        with patch('image_censor.tesseract_ocr',side_effect=[good,[{'text':'теде','confidence':.96}]]):
            ocr._pronoun_visual_recheck(ambiguous,source)
        self.assertEqual(ambiguous['words'][-1]['normalized'],'теде')
        self.assertNotIn('contextual_correction',ambiguous['words'][-1])

    def test_colloquial_interrogative_uses_whole_word_and_preserves_hula(self):
        line=sample('хуле ты мне сделаешь')
        self.assertEqual([w['text'] for w in line['words'] if w['profane']],['хуле'])
        fused=sample('хулеты мне скажешь',units('хуле ты мне скажешь'))
        self.assertEqual([w['text'] for w in fused['words']],['хуле','ты','мне','скажешь'])
        self.assertFalse(any(w['profane'] for w in sample('о хуле')['words']))
        self.assertFalse(any(w['profane'] for w in sample('хулиган')['words']))
        self.assertEqual([w['text'] for w in sample('хуля ты смеёшься')['words'] if w['profane']],['хуля'])
        self.assertFalse(any(w['profane'] for w in sample('хуля начальство')['words']))
        self.assertFalse(any(w['profane'] for w in sample('хуля это решение')['words']))
        self.assertFalse(any(w['profane'] for w in sample('похвала')['words']))

    def test_fused_neutral_slang_with_uncertain_terminal_expletive(self):
        for text,spaced in [('яфлексер длять','я флексер длять'),
                            ('яфлексердлять','я флексер длять'),
                            ('яфлексерблять','я флексер блять')]:
            with self.subTest(text=text):
                glyphs=[(ch,.6 if ch=='д' else confidence,box)
                        for ch,confidence,box in units(spaced)]
                result=sample(text,glyphs)
                self.assertEqual([w['normalized'] for w in result['words']],['я','флексер','блять'])
                self.assertEqual([w['profane'] for w in result['words']],[False,False,True])
                self.assertTrue(all(w['geometry_complete'] for w in result['words']))
        self.assertFalse(any(w['profane'] for w in sample('длить время')['words']))
        self.assertFalse(any(w['profane'] for w in sample('длять время')['words']))
        self.assertFalse(any(w['profane'] for w in sample('флексеры')['words']))
        self.assertFalse(any(w['profane'] for w in sample('употреблять')['words']))

    def test_colored_terminal_requires_consensus_across_masks(self):
        source=Image.new('RGB',(500,300),'red')
        line=sample('YEБKM',confidence=.58)
        line['chars'][-1]['confidence']=.46
        line['alternatives']=[{'text':'YEБKИ','confidence':.53,'engine':'cyrillic'}]
        with patch.object(ocr,'recognize_crop',side_effect=[('УЕБКИ',.51),('YEБKИ',.59),
                                                         ('УЕБКИ',.48),('YEБKИ',.60)]):
            recovered=ocr._colored_terminal_recheck(line,source)
        self.assertEqual(recovered['text'],'УЕБКИ')
        self.assertEqual(recovered['words'][0]['normalized'],'уебки')
        self.assertEqual(recovered['words'][0]['box'],line['words'][0]['box'])
        self.assertEqual([c['box'] for c in recovered['chars']],[c['box'] for c in line['chars']])
        with patch.object(ocr,'recognize_crop',side_effect=[('УЕБКИ',.51),('YEБKИ',.59),
                                                         ('УЕБКИ',.48),('YEБKM',.60)]):
            self.assertIs(ocr._colored_terminal_recheck(line,source),line)
        with patch.object(ocr,'recognize_crop') as reader:
            self.assertIs(ocr._colored_terminal_recheck(line,Image.new('RGB',(500,300),'gray')),line)
            reader.assert_not_called()

    def test_colored_seam_recognizes_confirmed_target_and_preserves_prefix(self):
        source=Image.new('RGB',(500,300),'purple')
        line=sample('TИYEbOK',units('TИ YEbOK'),confidence=.51)
        self.assertFalse(any(w['profane'] for w in line['words']))
        with patch.object(ocr,'recognize_crop',side_effect=[('YE6OK',.74),('YE6OK',.66)]):
            recovered=ocr._colored_seam_recheck(line,source)
        self.assertEqual(recovered['text'],'TИ УЕБОК')
        self.assertEqual([w['normalized'] for w in recovered['words']],['ти','уебок'])
        self.assertEqual([c['box'] for c in recovered['chars']],[c['box'] for c in line['chars']])
        self.assertEqual(recovered['contextual_correction'],'colored_seam_ocr_consensus')
        self.assertFalse(recovered['words'][0]['profane'])
        self.assertTrue(recovered['words'][1]['profane'])

    def test_colored_seam_requires_geometric_and_independent_evidence(self):
        source=Image.new('RGB',(500,300),'purple')
        line=sample('TИYEbOK',units('TИ YEbOK'),confidence=.51)
        with patch.object(ocr,'recognize_crop',side_effect=[('YE6OK',.74),('YEBOK',.78)]*2):
            self.assertIs(ocr._colored_seam_recheck(line,source),line)
        no_gap=sample('TИYEbOK',confidence=.51)
        with patch.object(ocr,'recognize_crop') as reader:
            self.assertIs(ocr._colored_seam_recheck(no_gap,source),no_gap)
            self.assertIs(ocr._colored_seam_recheck(line,Image.new('RGB',(500,300),'gray')),line)
            reader.assert_not_called()

    def test_color_mask_consensus_protects_neutral_words_and_geometry(self):
        from PIL import ImageDraw
        from line_semantic import plan_edits

        line = sample('нуче тай блять еще', confidence=.81)
        for word in line['words']:
            word['confidence'] = .75
        for char in line['chars']:
            char['confidence'] = .75
        source = Image.new('RGB', (500,300), 'white')
        draw = ImageDraw.Draw(source)
        x1,y1,x2,y2 = line['box']
        draw.rectangle((x1,y1,x1+(x2-x1)//4,y2), fill='yellow')
        reads = [('ну че там блять еще', .94)] * 4
        with patch.object(ocr,'recognize_crop',side_effect=reads):
            result = ocr._color_line_recheck(line,source)
        self.assertEqual(result['text'], 'ну че там блять еще')
        self.assertEqual([x['box'] for x in result['chars']], [x['box'] for x in line['chars']])
        self.assertEqual(plan_edits([result],allow_model=False)[0]['expected'], 'ну че там блин еще')
        with patch.object(ocr,'recognize_crop',side_effect=[('ну че том блять еще',.94),
                         ('ну че там блять еще',.94)]*2):
            self.assertIs(ocr._color_line_recheck(line,source),line)
        with patch.object(ocr,'recognize_crop',return_value=('ну че там блин еще',.94)):
            self.assertIs(ocr._color_line_recheck(line,source),line)
        clean = sample('нуче тай блин еще', confidence=.81)
        with patch.object(ocr,'recognize_crop') as reader:
            self.assertIs(ocr._color_line_recheck(clean,source),clean)
            reader.assert_not_called()

    def test_preposition_pronoun_boundary_preserves_real_words(self):
        from line_semantic import plan_edits
        for text, spaced, expected in (
                ('ХУЙ СНИМ!', 'ХУЙ С НИМ!', 'ФИГ С НИМ!'),
                ('блять кнему', 'блять к нему', 'блин к нему')):
            with self.subTest(text=text):
                line=sample(text,units(spaced))
                self.assertEqual(len(line['words']),3)
                plan=plan_edits([line],allow_model=False)[0]
                self.assertEqual(plan['expected'],expected)
        line=sample('блять сними',units('блять с ними'))
        self.assertEqual([w['text'] for w in line['words']],['блять','сними'])

    def test_contextual_fused_boundaries_require_linguistic_evidence(self):
        from line_semantic import plan_edits
        for original,expected in (
                ('ЕБУЧИЙДОЖДЬ','ДУРАЦКИЙ ДОЖДЬ'),
                ('Что захеровина','Что за дрянь'),
                ('ну вый долбаёбы','ну вы и дуралеи')):
            with self.subTest(original=original):
                planned=plan_edits([sample(original)],allow_model=False)[0]
                self.assertEqual(planned['expected'],expected)
                self.assertFalse(planned['unresolved'])
        self.assertTrue(ocr._suspicious(sample('В рот это едал',confidence=.94)))
        self.assertFalse(any(w['profane'] for w in sample('едал суп')['words']))
        self.assertFalse(ocr._suspicious(sample('едал суп',confidence=.95)))
        self.assertFalse(any(w['profane'] for w in sample('Что за книга')['words']))

    def test_complete_profane_inflection_is_not_split_into_dictionary_tail(self):
        for original in ('ОХУИТЕЛЬНЫЙ ПЛАН','АХУИТЕЛЬНЫХ ИДЕЙ','Пиздюлей тебе надо','Пиздюлями не кидайся'):
            with self.subTest(original=original):
                rendered=sample(original)
                self.assertEqual([w['text'] for w in rendered['words'] if w['profane']],[original.split()[0]])

    def test_cursive_latin_transcription_requires_mixed_script_agreement(self):
        first=sample('Tusga',confidence=.94)
        second=sample('Tu3ga',confidence=.68)
        result=ocr._cursive_relabel(first,second)
        self.assertEqual(result['text'],'Пизда')
        self.assertTrue(result['words'][0]['profane'])
        self.assertEqual([x['box'] for x in result['chars']],[x['box'] for x in first['chars']])
        self.assertEqual(ocr._cursive_relabel(first,sample('Tusga'))['text'],'Tusga')
        self.assertEqual(ocr._cursive_relabel(first,sample('Tu3ga',confidence=.35))['text'],'Tusga')
        self.assertEqual(ocr._cursive_relabel(sample('Tosga'),second)['text'],'Tosga')

    def test_negated_imperative_and_neutral_particle_boundaries(self):
        result=sample('Нееби мне мозги',units('Нееби мне мозги'))
        self.assertEqual([w['text'] for w in result['words']],['Не','еби','мне','мозги'])
        self.assertEqual([w['text'] for w in result['words'] if w['profane']],['еби'])
        line=sample('какой жеты еблан',units('какой же ты еблан'))
        self.assertEqual([w['text'] for w in line['words']],['какой','же','ты','еблан'])
        self.assertFalse(any(w['profane'] for w in sample('Неединый')['words']))

    def test_exact_word_offsets_and_character_boxes(self):
        line = sample('В РОТ ЕГО ЕБАТЬ!')
        self.assertEqual(line['text'], 'В РОТ ЕГО ЕБАТЬ!')
        self.assertEqual([w['text'] for w in line['words']], ['В', 'РОТ', 'ЕГО', 'ЕБАТЬ'])
        target = line['words'][-1]
        self.assertEqual(line['text'][target['start']:target['end']], 'ЕБАТЬ')
        self.assertEqual(target['normalized'], 'ебать')
        self.assertTrue(target['profane'])
        self.assertTrue(target['geometry_complete'])
        self.assertTrue(all(not w['profane'] for w in line['words'][:-1]))
        self.assertLessEqual(line['words'][-2]['box'][2], target['box'][0])
        self.assertEqual(len([c for c in line['chars'] if c['start'] >= target['start']
                              and c['end'] <= target['end']]), 5)

    def test_multiple_terms_and_clean_neighbors(self):
        line = sample('ЕСЛИ ТЫ ДОЛБОЁБОМ СЕБЯ СЧИТАЕШЬ ВСПОМНИ ЕБЛАНОВ')
        self.assertEqual([w['text'] for w in line['words'] if w['profane']], ['ДОЛБОЁБОМ', 'ЕБЛАНОВ'])
        self.assertTrue(line['geometry_complete'])

    def test_ocr_fragmented_word_join_without_gluing_real_words(self):
        for text, expected in [('В РОТ ЕГО ЕБ АТЬ', 'ЕБ АТЬ'), ('ВСПОМНИ ДОЛБО ЕБОМ', 'ДОЛБО ЕБОМ'),
                               ('ИДИ НА ХУЙ', 'НА ХУЙ')]:
            with self.subTest(text=text):
                result = sample(text)
                bad = [w for w in result['words'] if w['profane']]
                self.assertEqual([w['text'] for w in bad], [expected])
                self.assertEqual(result['text'][bad[0]['start']:bad[0]['end']], expected)
        self.assertEqual([w['text'] for w in sample('БЛЯ ТЫ ВИДЕЛ')['words'] if w['profane']], ['БЛЯ'])
        self.assertFalse(any(w['profane'] for w in sample('У ПОТРЕБ ЛЯТЬ')['words']))

    def test_anchored_obfuscations(self):
        for word in ('заибався','заїбався','заібався','заибался','заєбався', 'ИБАТЬ'):
            with self.subTest(word=word):
                self.assertTrue(sample(word)['words'][0]['profane'])
                self.assertTrue(is_profanity(ocr.normalize_profanity(word)))
        self.assertEqual(ocr.normalize_profanity('заибався :('), 'заебался :(')
        for word in ('прибавка','сибирь','вибратор','хлебать','забирать','сибарит', 'употреблять'):
            with self.subTest(word=word):
                self.assertFalse(sample(word)['words'][0]['profane'])

    def test_missing_spaces_preserve_neutral_words(self):
        for text, expected, spaced in (
                ('МНЕПОХУЙ','ПОХУЙ','МНЕ ПОХУЙ'),
                ('ТЫЕБАНУТЫЙ','ЕБАНУТЫЙ','ТЫ ЕБАНУТЫЙ'),
                ('ДАЖЕОНИОХУЕЛИ','ОХУЕЛИ','ДАЖЕ ОНИ ОХУЕЛИ'),
                ('HYПOПИ3ДИ','ПOПИ3ДИ','HY ПOПИ3ДИ'),
                ('Нампиздец','пиздец','Нам пиздец'),
                ('Вампиздец','пиздец','Вам пиздец'),
                ('ТЫХУЙ','ХУЙ','ТЫ ХУЙ'),
                ('ЯБЛЯ','БЛЯ','Я БЛЯ'),
                ('НАМРАЗЪЕБАЛИ','РАЗЪЕБАЛИ','НАМ РАЗЪЕБАЛИ'),
                ('ХУЁВЫЙДЕНЬ','ХУЁВЫЙ','ХУЁВЫЙ ДЕНЬ'),
                ('РАССКАЗБЫВАЛОГОПИЗДАБОЛА','ПИЗДАБОЛА','РАССКАЗ БЫВАЛОГО ПИЗДАБОЛА')):
            with self.subTest(text=text):
                line=sample(text,units(spaced))
                self.assertEqual([w['text'] for w in line['words'] if w['profane']],[expected])
                self.assertTrue(all(w['geometry_complete'] for w in line['words']))
        for text in ('пиздабола','мудачила','ебанутый','пиздюлей','одновременно','однохуйственно',
                     'нехуй','нихуя','разъебали','съебался','въебу','разъебанный'):
            if text == 'одновременно':
                self.assertFalse(any(w['profane'] for w in sample(text)['words']))
                continue
            self.assertEqual([w['text'] for w in sample(text)['words'] if w['profane']],[text])

    def test_latin_account_fragments_do_not_create_expletives(self):
        from line_semantic import plan_edits
        for text in ('@studio.ent', 'archive.ENT', 'maker.ent.', '.ent', 'ENT',
                     'ent.media', '@neo.nox', 'n0x', 'studio.enta', 'content',
                     '@music.еnt', 'photo.enт', 'еnt.records', '@еnt'):
            with self.subTest(text=text):
                self.assertFalse(is_profanity(ocr.normalize_profanity(text)))
                row=sample(text)
                self.assertFalse(any(w['profane'] for w in row['words']))
                plan=plan_edits([row],allow_model=False)[0]
                self.assertEqual(plan['expected'],text)
                self.assertFalse(plan['edits'] or plan['unresolved'])

    def test_latin_handle_does_not_hide_neighbouring_profanity(self):
        from line_semantic import plan_edits
        for text,target in (('@studio.ent БЛЯ', 'БЛЯ'), ('@archive.ent ёnta', 'ёnta'),
                            ('@no.nox ХУЯRИТЬ', 'ХУЯRИТЬ'), ('епт studio.ent', 'епт'),
                            ('studio.ent.xуй', 'xуй'), ('@ent.PIZDA', 'PIZDA'),
                            ('studio.ent blyat', 'blyat'), ('khuy @neo.nox', 'khuy'),
                            ('@studio.епт', 'епт'), ('@art.еnt еnt', 'еnt'),
                            ('@art.enт eпт', 'eпт'), ('@art.еnt ёnta', 'ёnta')):
            with self.subTest(text=text):
                row=sample(text)
                self.assertTrue(is_profanity(ocr.normalize_profanity(text)))
                bad,=[w for w in row['words'] if w['profane']]
                self.assertEqual(text[bad['start']:bad['end']],target)
                plan=plan_edits([row],allow_model=False)[0]
                # Even a transliteration without a vetted replacement
                # must remain a target for the censor.
                self.assertTrue(plan['edits'] or plan['unresolved'])
                for item in plan['edits']+plan['unresolved']:
                    self.assertEqual(text[item['start']:item['end']],target)

    def test_visual_aliases_and_explicit_masks(self):
        for text in ('CYKA','6ля','ё6о60','НИЗДЕЦ','пuздец','хүй','ёnta','Бл*ть','ye6y'):
            with self.subTest(text=text):
                result=sample(text)
                self.assertEqual([w['text'] for w in result['words'] if w['profane']],[text])
        for text in ('Подстрахуй','Чебурашка','небо','YOUR','COCKTAIL'):
            self.assertFalse(any(w['profane'] for w in sample(text)['words']),text)

    def test_normalized_spelling_keeps_russian_letters(self):
        for text in ('хуёвый','ебанутый','нахуй','хуйню','пиздюлей','выёбывайся'):
            with self.subTest(text=text):
                result=sample(text.upper())
                self.assertEqual(result['words'][0]['normalized'],text)
                self.assertTrue(result['words'][0]['profane'])

    def test_contextual_geographical_titles_are_narrow(self):
        for text in ('Тихуйский заповедник','Сухуйская область','Тихуйские острова',
                     'Херсонский район','Чебоксарский округ'):
            with self.subTest(text=text):
                self.assertFalse(any(w['profane'] for w in sample(text)['words']))
        for text in ('Тихуйский пацан','Тихуйский','ТИХУЙСКИЙ РАЙОН','Нахуйский район',
                     'Похуйская область','Хуёвский заповедник','Пиздовский район',
                     'Тихуйский, заповедник','Тихуйский пиздец'):
            with self.subTest(text=text):
                self.assertTrue(any(w['profane'] for w in sample(text)['words']))

    def test_contextual_single_glyph_adjective_recovery(self):
        for text,expected in (('Ёданый стыд','ёбаный'),('Ёданая погода','ёбаная'),
                              ('Еданый кошмар','ебаный'),('Ты ёданый','ёбаный'),
                              ('Ёданого дня','ёбаного')):
            with self.subTest(text=text):
                targets=[w for w in sample(text)['words'] if w['profane']]
                self.assertEqual([w['normalized'] for w in targets],[expected])
                self.assertEqual(targets[0]['contextual_correction'],'adjective_visual_root')
                self.assertTrue(targets[0]['geometry_complete'])
        for text in ('Ёданый','Ёданый ходить','перееданный пирог','заеданный завтрак',
                     'съеденный хлеб','неданный ответ','Наданный адрес'):
            with self.subTest(text=text):
                self.assertFalse(any(w['profane'] for w in sample(text)['words']))
        primary=sample('Ёданый',confidence=.80)
        self.assertTrue(ocr._words(primary['text'],primary['chars'],primary['box'],'Ёбаный')[0]['profane'])

    def test_two_recognizers_agree_on_complete_alias_despite_trailing_overlay(self):
        primary = sample('заибавсяе6', confidence=.60)
        alternate = sample('заибавсявь', confidence=.54)
        merged = ocr._merge_recognizers([primary], [alternate])[0]
        target = [w for w in merged['words'] if w['profane']]
        self.assertEqual([w['text'] for w in target], ['заибався'])
        self.assertEqual(target[0]['normalized'], 'заебался')
        self.assertEqual(target[0]['end'], 8)
        self.assertEqual(merged['words'][-1]['text'], 'е6')

    def test_missing_glyph_geometry_never_crosses_adjacent_word(self):
        line = sample('ТЫ УРОД', units('ТЫ УОД'))
        self.assertFalse(line['geometry_complete'])
        target = line['words'][-1]
        self.assertIsNone(target['box'])
        self.assertFalse(target['geometry_complete'])
        sole = sample('МУДАК', units('МУАК'))
        self.assertEqual(sole['words'][0]['box'], sole['box'])
        self.assertTrue(sole['words'][0]['geometry_complete'])

    def test_grouped_character_boxes_do_not_claim_exact_partial_geometry(self):
        line = sample('ТЫ МУДАК', [('ТЫМУДАК', .9, polygon(10,15,145,22))])
        self.assertTrue(all(ch['approximate'] for ch in line['chars']))
        self.assertTrue(all(w['box'] is None for w in line['words']))
        self.assertTrue(line['words'][1]['profane'])

    def test_lines_do_not_shift_if_a_glyph_group_is_missing(self):
        result = SimpleNamespace(txts=['ЧАЙ','МУДАК'], boxes=[polygon(0,0,120,26), polygon(0,80,150,26)],
                                 scores=[.9,.9], word_results=[units('МУДАК',10,82)])
        actual = ocr._read_result(result, 400,200)
        self.assertEqual(actual[0]['text'], 'ЧАЙ')
        self.assertTrue(all(ch['box'] is None for ch in actual[0]['chars']))
        self.assertEqual(actual[1]['text'], 'МУДАК')
        self.assertTrue(all(ch['box'][1] >= 80 for ch in actual[1]['chars']))

    def test_detector_coordinates_rescale_to_source(self):
        result = SimpleNamespace(txts=['МУДАК'], boxes=[polygon(20,30,160,40)], scores=[.9],
                                 word_results=[units('МУДАК',24,32,glyph_width=20)])
        line = ocr._read_result(result,200,120,2,2)[0]
        self.assertEqual(line['box'], [10,15,90,35])
        self.assertEqual(line['chars'][0]['box'], [12,16,22,27])

    def test_confident_clean_line_does_not_run_second_recognizer(self):
        im = Image.new('RGBA',(200,100),(255,255,255,0))
        with patch.object(ocr,'_run',return_value=[sample('ПРИВЕТ', confidence=.95)]) as run:
            result = ocr.recognize_lines(im)
        self.assertEqual(run.call_count, 1)
        self.assertFalse(result[0]['uncertain'])

    def test_empty_primary_gets_rescaled_retry(self):
        im = Image.new('RGB',(200,100),'white')
        with patch.object(ocr,'_run',side_effect=[[],[sample('МУДАК')]]) as run:
            result = ocr.recognize_lines(im)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.kwargs['scale'],2.)
        self.assertTrue(result[0]['words'][0]['profane'])

    def test_independent_reader_recovers_uncertain_glyphs(self):
        im=Image.new('RGB',(500,100),'white')
        primary=sample('ФОБНА',confidence=.61)
        l,t,r,b=primary['box']
        row={'text':'ГОВНА','x':l,'y':t,'width':r-l,'height':b-t,'confidence':.99}
        with patch.object(ocr,'_recognize_easy',return_value=[row]):
            line=ocr._merge_easy([primary],im)[0]
        self.assertEqual(line['text'],'ГОВНА')
        self.assertEqual(line['engine'],'easyocr')
        self.assertTrue(line['words'][0]['profane'])
        self.assertTrue(line['words'][0]['geometry_complete'])
        self.assertEqual([c['box'] for c in line['chars']],[c['box'] for c in primary['chars']])

    def test_independent_reader_does_not_invent_coordinates(self):
        im=Image.new('RGB',(500,100),'white')
        row={'text':'ДА БЛЯТЬ','x':20,'y':20,'width':200,'height':50,'confidence':.99}
        with patch.object(ocr,'_recognize_easy',return_value=[row]):
            line=ocr._merge_easy([],im)[0]
        self.assertTrue(line['uncertain'])
        self.assertFalse(line['geometry_complete'])
        self.assertIsNone(line['words'][-1]['box'])

    def test_independent_reader_skip_high_confidence_clean_and_low_scored_guesses(self):
        im=Image.new('RGB',(500,100),'white')
        row={'text':'БЛЯТЬ','x':20,'y':20,'width':200,'height':50,'confidence':.42}
        with patch.object(ocr,'_recognize_easy',return_value=[row]) as recognize:
            self.assertTrue(ocr._merge_easy([sample('ПРИВЕТ',confidence=.99)],im))
            self.assertEqual(recognize.call_count,0)
            self.assertEqual(ocr._merge_easy([],im),[])
            self.assertEqual(recognize.call_count,1)

    def test_unavailable_models_are_typed_and_no_runtime_download(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'CURSEWASH_RAPIDOCR_MODEL_DIR':folder}):
            self.assertFalse(ocr.is_available())
            with self.assertRaises(ocr.LineOCRUnavailable):
                ocr._model_path('cyrillic')

    def test_rec_only_does_not_leave_detector_disabled(self):
        im = Image.new('RGB', (250,90),'white')
        rec = SimpleNamespace(txts=['ПРИВЕТ'], scores=[.95])
        detection = SimpleNamespace(txts=['ПРИВЕТ'], scores=[.95],
                                    boxes=[polygon(10,20,110,24)], word_results=[units('ПРИВЕТ',12,20)])
        with patch.object(ocr,'_engine') as engine:
            engine.return_value.side_effect = [rec, detection]
            self.assertEqual(ocr.recognize_crop(im), ('ПРИВЕТ', .95))
            self.assertEqual(ocr.recognize_lines(im)[0]['text'],'ПРИВЕТ')
            self.assertFalse(engine.return_value.call_args_list[0].kwargs['use_det'])
            self.assertTrue(engine.return_value.call_args_list[1].kwargs['use_det'])


if __name__ == '__main__':
    unittest.main()
