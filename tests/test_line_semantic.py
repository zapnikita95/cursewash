import re
import unittest

from line_semantic import plan_edits
from russian_profanity import profanity_spans


def line(text, aliases=None):
    aliases = aliases or {}
    words = []
    for token in re.finditer(r'[А-Яа-яЁё]+', text):
        value = token.group()
        canonical = aliases.get(value, value)
        words.append({'text': value, 'start': token.start(), 'end': token.end(),
                      'normalized': canonical, 'profane': bool(profanity_spans(canonical))})
    return {'text': text, 'words': words}


class LineSemanticTests(unittest.TestCase):
    def test_contact_verb_complete_active_participle_declension(self):
        endings=('ий','его','ему','им','ем','ая','ей','ую','ее','ие','их','ими','ею')
        for source_stem,replacement_stem in (('ебущ','шпёхающ'),('ебавш','шпёхавш')):
            for ending in endings:
                for reflexive,context in (('', ' её'),('ся',' с ней')):
                    source=source_stem+ending+reflexive+context
                    expected=replacement_stem+ending+reflexive+context
                    with self.subTest(source=source):
                        result=plan_edits([line(source)],allow_model=False)[0]
                        self.assertEqual(result['expected'],expected)
                        self.assertFalse(result['unresolved'])

    def test_contact_verb_gerunds_and_contextual_variants(self):
        pairs=(('Ебя её','Шпёхая её'),('Ебавшись с ней','Шпёхавшись с ней'),
               ('Ебавшись с задачей','Возившись с задачей'),('Поебусь с ней','Пошпёхаюсь с ней'),
               ('Поебусь с задачей','Повожусь с задачей'),('ЕБУЩЕГОСЯ','ШПЁХАЮЩЕГОСЯ'),
               ('ЕБЕТСЯ','ШПЁХАЕТСЯ'),('ебааавшийся','шпёёёхавшийся'),
               ('Он ебётся с этим мужчиной','Он шпёхается с этим мужчиной'),
               ('Он ебётся с этим принтером','Он возится с этим принтером'),
               ('Меня это не ебёт','Меня это не волнует'),('Не еби мне мозги','Не морочь мне голову'),
               ('Проёбывавшийся на экзамене','Ошибавшийся на экзамене'),
               ('Оно ебало её','Оно шпёхало её'),('Ебало','Лицо'))
        for source,expected in pairs:
            with self.subTest(source=source):
                result=plan_edits([line(source)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_reflexive_verbs_and_different_contexts(self):
        pairs = (
            ('Он с ней ебётся','Он с ней шпёхается'),
            ('Они ебутся','Они шпёхаются'),
            ('Он ебёёёётся','Он шпёёёёхается'),
            ('Мы ебемся','Мы шпёхаемся'),
            ('Я ебусь с этой программой','Я вожусь с этой программой'),
            ('Не ебись с файлом','Не возись с файлом'),
            ('Он поебался с настройками','Он повозился с настройками'),
            ('Ты отъебёшься','Ты отстанешь'),
            ('Отъебитесь от него','Отстаньте от него'),
            ('Не доёбывайся до людей','Не докапывайся до людей'),
            ('Они подъёбывают меня','Они подкалывают меня'),
            ('Меня заёбывает шум','Меня достаёт шум'),
            ('Не наебись','Не ошибись'),
            ('Съебись отсюда','Смойся отсюда'),
            ('Не разъебись','Не разбейся'),
            ('Похуисты','Пофигисты'),
            ('Пиздун','Врун'),
            ('Блядство','Бесчинство'),
            ('Долбоебизм','Глупость'),
            ('Не залупайся','Не возмущайся'),
            ('Пускай ебётся сам со своей задачей','Пускай возится сам со своей задачей'),
            ('Ебани по мячу посильнее','Ударь по мячу посильнее'),
            ('Пиздани по столу','Ударь по столу'),
            ('Он пиздит товар из магазина','Он крадёт товар из магазина'),
            ('Этот наебщик снова обманул клиентов','Этот мошенник снова обманул клиентов'),
            ('Мы проебали поезд','Мы пропустили поезд'),
            ('Не проеби шанс','Не упусти шанс'),
            ('Что за хуёвина лежит на столе?','Что за штука лежит на столе?'),
            ('Сукин сын ещё вернётся','Негодяй ещё вернётся'),
            ('Она сделала педикюр','Она сделала педикюр'),
            ('Заебись','Отлично'),
            ('Заебавшийся','Уставший'),
            ('Подъебывая','Подкалывая'),
            ('Съебавшись','Смывшись'),
            ('Наебавший','Обманувший'),
            ('Наебщица','Обманщица'),
            ('Проебанный','Потерянный'),
            ('Хуярить','Фигачить'),
            ('Хуякнул','Шарахнул'),
            ('Нахера','Зачем'),
            ('Блядовать','Гулять'),
            ('ты пиздюшка','ты малявка'),
            ('пиздюкать домой','топать домой'),
            ('пиздюкать матом','ругаться матом'),
            ('пиздюкать по столу','стучать по столу'),
        )
        for original, expected in pairs:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertFalse(result['unresolved'])
                self.assertEqual(result['expected'].casefold(),expected.casefold())

    def test_interjections_and_predicate_across_lines(self):
        plans=plan_edits([line('сука блять ебаный'),line('пиздец нахуй я все'),
                          line('это в рот ебал')],allow_model=False)
        self.assertEqual([p['expected'].casefold() for p in plans],
                         ['блин ну это','полный кошмар я все','это терпеть не могу'])

    def test_embedded_idioms_preserve_meaning(self):
        for original,expected in (
            ('Это в рот ебал','Это оставил без внимания'),
            ('Это в рот ебала','Это оставила без внимания'),
            ('Это в рот ебали','Это оставили без внимания'),
            ('Пиздец нахуй','Полный кошмар'),
            ('Да поебать мне','Да всё равно'),
        ):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'].casefold(),expected.casefold())

    def test_exhaustion_indifference_and_adverb(self):
        for original,expected in (
            ('Дебил,','Болван,'),
            ('Дебилы','Болваны'),
            ('ЗАЕБАНАЯ НАХУЙ','ОЧЕНЬ УСТАВШАЯ'),
            ('Мне поебать','Мне всё равно'),
            ('Да поебать мне','Да всё равно'),
            ('Как же мне хуёво','Как же мне плохо'),
        ):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'].casefold(),expected.casefold())
                self.assertFalse(result['unresolved'])

    def test_dismissal_question_and_state_variations(self):
        cases=(
            ('ИДИ ТЫ НАХУЙ','ИДИ ТЫ ПРОЧЬ'),
            ('Иди нахуй отсюда','Иди прочь отсюда'),
            ('Пошёл ты нахуй','Пошёл ты прочь'),
            ('Пошлите его нахуй','Пошлите его прочь'),
            ('Нахуй надо','Зачем это нужно'),
            ('Нахуя нужно?','Зачем это нужно?'),
            ('Я хуй знает вообще','Я не знаю вообще'),
            ('Мы в пизде','Мы в беде'),
        )
        for original,expected in cases:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'].casefold(),expected.casefold())
                self.assertFalse(result['unresolved'])

    def test_elongated_exclamation_across_distant_rows(self):
        lines=[line('ЕБААААААТЬ МОЙ'),line('РОТ НАХУЙ')]
        lines[0].update(box=[0,0,180,30],confidence=.97,uncertain=False)
        lines[1].update(box=[10,200,170,230],confidence=.95,uncertain=False)
        plans=plan_edits(lines,allow_model=False)
        self.assertEqual([p['expected'] for p in plans],['Н'+'У'*6,'НИЧЕГО СЕБЕ, БЛИН'])
        self.assertFalse(any(p['unresolved'] for p in plans))

    def test_rabbit_timestamp_and_arbitrary_stretch_do_not_change_interjection_role(self):
        for count in (1,6,37,1000):
            lines=[line('ЕБ'+'А'*count+'ТЬ МОЙ'),line('РОТ НАХУЙ:50')]
            lines[0].update(box=[0,0,180,30],confidence=.97,uncertain=False)
            lines[1].update(box=[10,200,170,230],confidence=.95,uncertain=False)
            plans=plan_edits(lines,allow_model=False)
            self.assertEqual([p['expected'] for p in plans],['Н'+'У'*min(count,8),'НИЧЕГО СЕБЕ, БЛИН:50'])
            self.assertEqual([[w['text'] for w in p['edits'][0]['targets']] for p in plans],
                             [['ЕБ'+'А'*count+'ТЬ','МОЙ'],['РОТ','НАХУЙ']])
            self.assertFalse(any(p['unresolved'] for p in plans))
        self.assertEqual(plan_edits([line('Я, нахуй, устал')],allow_model=False)[0]['expected'],
                         'Я, блин, устал')
        for count in (3,37,1000):
            for source,expected in (('БЛ'+'Я'*count,'БЛ'+'И'*min(count,8)+'Н'),
                                    ('ЕБ'+'А'*count+'ТЬ','ОФИГ'+'Е'*min(count,8)+'ТЬ'),
                                    ('ВЫЕБ'+'А'*count+'ТЬ','УДЕЛ'+'А'*min(count,8)+'ТЬ')):
                result=plan_edits([line(source)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_surprise_idiom_consumes_body_part_and_keeps_context(self):
        for source,expected in (
            ('Ебать мой рот!', 'Ну ничего себе!'),
            ('Ебааать мой хуй, вот это поворот!', 'Нууу ничего себе, вот это поворот!'),
            ('Ебаааать мой рот, нахуй!', 'Нуууу ничего себе, блин!'),
            ('Ебать мой хуй нахуууй!', 'Нууу ничего себе, блин!'),
        ):
            with self.subTest(source=source):
                result=plan_edits([line(source)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertEqual(len(result['edits']),1)
                self.assertIn('мой',[w['text'] for w in result['edits'][0]['targets']])
                self.assertFalse(result['unresolved'])
        rows=[line('ЕБАТЬ'),line('МОЙ ХУЙ!')]
        for row in rows:row['confidence']=.95
        self.assertEqual([p['expected'] for p in plan_edits(rows,allow_model=False)],
                         ['НУ','НИЧЕГО СЕБЕ!'])
        ordinary='Открой мой рот.'
        self.assertEqual(plan_edits([line(ordinary)],allow_model=False)[0]['expected'],ordinary)
        self.assertEqual(plan_edits([line('Все охуеют')],allow_model=False)[0]['expected'],'Все офигеют')

    def test_vyeb_morphology_context_and_no_model(self):
        cases=(('выебать','уделать'),('выебу','уделаю'),('выебешь','уделаешь'),
               ('выебет','уделает'),('выебем','уделаем'),('выебете','уделаете'),('выебут','уделают'),
               ('выебал','уделал'),('выебала','уделала'),('выебало','уделало'),('выебали','уделали'),
               ('выеби','уделай'),('выебите','уделайте'),('выеби меня','обними меня'),
               ('выебите нас','обнимите нас'),('выебавший','уделавший'),('выебанный','уделанный'),
               ('выебаться','покрасоваться'),('выебусь','покрасуюсь'),('выебешься','покрасуешься'),
               ('выебнулся','покрасовался'),('выебнулась','покрасовалась'),('выебнуться','покрасоваться'),
               ('выёбываться','выпендриваться'),('выёбывайся','выпендривайся'),('выёбываюсь','выпендриваюсь'),
               ('выёбывать','унижать'),('выёбываю','унижаю'),('выебоны','выкрутасы'),
               ('выебавшем','уделавшем'),('выебаешь','уделаешь'),('выебавшихся','покрасовавшихся'),
               ('выёбывающемся','выпендривающемся'),('выебая','унижая'),('выебши','уделав'))
        for source,target in cases:
            with self.subTest(source=source):
                plan=plan_edits([line(source)],allow_model=False)[0]
                self.assertEqual(plan['expected'],target)
                self.assertFalse(plan['unresolved'])

    def test_rough_context_with_optional_level(self):
        from russian_profanity import use_profanity_level
        self.assertEqual(plan_edits([line('Мне срать')],allow_model=False)[0]['expected'],'Мне срать')
        with use_profanity_level('extended'):
            cases=(('Мне срать на это','Мне плевать на это'),
                   ('Срать вечно','Плевать вечно'),
                   ('Мы в жопе','Мы в беде'))
            for original,expected in cases:
                with self.subTest(original=original):
                    plan=plan_edits([line(original)],allow_model=False)[0]
                    self.assertEqual(plan['expected'].casefold(),expected.casefold())
                    self.assertFalse(plan['unresolved'])

    def test_face_noun_preserves_anatomical_meaning_and_grammatical_role(self):
        cases = (
            ('Но еблет тебе разгрызу', 'Но лицо тебе разгрызу'),
            ('Разобью тебе еблет', 'Разобью тебе лицо'),
            ('У него нет еблета', 'У него нет лица'),
            ('По еблету', 'По лицу'),
            ('С ебальником', 'С лицом'),
            ('По ебалу', 'По лицу'),
            ('С ебала', 'С лица'),
            ('Ты еблет', 'Ты наглец'),
        )
        for original,expected in cases:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_colloquial_interrogative_uses_missing_object_or_reason(self):
        for original,expected in (
                ('хуле ты мне сделаешь','что ты мне сделаешь'),
                ('хули ты мне сделаешь','что ты мне сделаешь'),
                ('хулле ты мне сделаешь','что ты мне сделаешь'),
                ('хуль тебе нужно','что тебе нужно'),
                ('хули ты сделал это','зачем ты сделал это'),
                ('хуле ты пришёл','зачем ты пришёл')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_whole_question_idiom_preserves_surrounding_words_and_punctuation(self):
        for original,expected in (
                ('С хуя ли?', 'С какой стати?'),
                ('А с хуя ли я должен?', 'А с какой стати я должен?'),
                ('СХУЯЛИ ОН РЕШИЛ?', 'С КАКОЙ СТАТИ ОН РЕШИЛ?'),
                ('С хуя ль я должен?', 'С какой стати я должен?')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
                self.assertEqual(len(result['edits']),1)
                self.assertEqual(result['edits'][0]['basis'],'contextual_idiom')

    def test_postposed_question_emphasis_is_not_directional(self):
        for original,expected in (
                ('смысле нахуй','в смысле вообще'),
                ('В смысле нахуй?','В смысле вообще?'),
                ('Что нахуй ты делаешь?','Что вообще ты делаешь?'),
                ('Зачем нахуй ты пришёл?','Зачем вообще ты пришёл?'),
                ('Пошёл нахуй','Пошёл прочь')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])

    def test_cross_line_exclamation_marks_both_intervals_but_keeps_caption_prefix(self):
        from line_semantic import mark_cross_line_idioms
        for originals,expected in ((('ПОЯВИЛСЯ В РОТ','ЕБИСЬ!'),('ПОЯВИЛСЯ —','Ё-МОЁ!')),
                                   (('В РОТ','ЕБАТЬ!'),('ДА ЧТО Ж','ТАКОЕ!')),
                                   (('Ох, случилось в рот','ебись!'),('Ох, случилось —','ё-моё!'))):
            with self.subTest(originals=originals):
                lines=[line(value) for value in originals]
                lines[0]['box']=[0,0,180,30];lines[1]['box']=[40,34,140,64]
                mark_cross_line_idioms(lines)
                self.assertTrue(any(word['profane'] for word in lines[0]['words']))
                if originals[0].startswith('ПОЯВИЛСЯ'):
                    self.assertFalse(lines[0]['words'][0]['profane'])
                plans=plan_edits(lines,allow_model=False)
                self.assertEqual([r['expected'] for r in plans],list(expected))
                self.assertEqual([r['edits'][0]['basis'] for r in plans],['contextual_cross_line_idiom']*2)
                self.assertTrue(all(not r['unresolved'] for r in plans))

    def test_cross_line_exclamation_requires_geometrically_adjacent_rows(self):
        from line_semantic import mark_cross_line_idioms
        lines=[line('В рот'),line('Ебись!')]
        lines[0]['box']=[0,0,100,30];lines[1]['box']=[0,200,100,230]
        mark_cross_line_idioms(lines)
        self.assertTrue(all(not word['profane'] for word in lines[0]['words']))
        self.assertFalse(any('obscene_phrase' in word for row in lines for word in row['words']))
        lines[1]=line('Ебись с ним!')
        lines[1]['box']=[0,34,100,64]
        mark_cross_line_idioms(lines)
        self.assertFalse(any('obscene_phrase' in word for row in lines for word in row['words']))

    def test_degree_idiom_preserves_the_complete_expression_across_rows(self):
        for originals,expected in ((('ВЫСШИЙ','ПИЗДЕЦ!'),('ПОЛНЫЙ','КОШМАР!')),
                                   (('Это высочайший','пиздец.'),('Это полный','кошмар.'))):
            with self.subTest(originals=originals):
                lines=[line(value) for value in originals]
                lines[0]['box']=[0,0,180,30];lines[1]['box']=[20,36,160,66]
                plans=plan_edits(lines,allow_model=False)
                self.assertEqual([r['expected'] for r in plans],list(expected))
                self.assertEqual([r['edits'][0]['basis'] for r in plans],['contextual_cross_line_idiom']*2)
                self.assertTrue(all(not r['unresolved'] for r in plans))
        same=plan_edits([line('ВЫСШИЙ ПИЗДЕЦ!')],allow_model=False)[0]
        self.assertEqual(same['expected'],'ПОЛНЫЙ КОШМАР!')
        # A standalone, geometrically complete degree adjective can be
        # corroborated by the confident next noun even if OCR is uncertain.
        rows=[line('ВЫСШИЙ'),line('ПИЗДЕЦ!')]
        rows[0].update(box=[0,0,180,30],confidence=.67,uncertain=True)
        rows[0]['words'][0]['geometry_complete']=True
        rows[1].update(box=[0,36,180,66],confidence=.92,uncertain=False)
        self.assertEqual([r['expected'] for r in plan_edits(rows,allow_model=False)],['ПОЛНЫЙ','КОШМАР!'])
        rows=[line('Это высший'),line('ПИЗДЕЦ!')]
        rows[0].update(box=[0,0,180,30],confidence=.67,uncertain=True)
        for word in rows[0]['words']:word['geometry_complete']=True
        rows[1].update(box=[0,36,180,66],confidence=.92,uncertain=False)
        self.assertEqual(plan_edits(rows,allow_model=False)[0]['expected'],'Это высший')

    def test_shouting_simile_is_intensity_and_keeps_original_verb(self):
        for original,expected in (('ОРУКАКСУЧКА','ОРУ ВО ВЕСЬ ГОЛОС'),
                                  ('Я кричу как сука!','Я кричу во весь голос!'),
                                  ('Он орал как сучка всю ночь','Он орал во весь голос всю ночь'),
                                  ('КРИЧИМ КАК СУКИ!','КРИЧИМ ВО ВЕСЬ ГОЛОС!')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertEqual(result['edits'][0]['basis'],'contextual_intensity_simile')
                self.assertFalse(result['unresolved'])
        # Also exercise a real CTC split, preserving immutable source offsets.
        source={'text':'ОРУКАКСУЧКА','words':[{'text':'ОРУ','start':0,'end':3,'profane':False},
                {'text':'КАК','start':3,'end':6,'profane':False},
                {'text':'СУЧКА','start':6,'end':11,'profane':True}]}
        self.assertEqual(plan_edits([source],allow_model=False)[0]['expected'],'ОРУ ВО ВЕСЬ ГОЛОС')
        result=plan_edits([line('Кричу как чайка')],allow_model=False)[0]
        self.assertEqual(result['expected'],'Кричу как чайка')
        self.assertFalse(result['edits'])

    def test_repeated_body_part_contact_keeps_parallel_structure_and_case(self):
        for original,expected in (('Хуй об хуй','Лоб об лоб'),('Я могу только хуй об хуй','Я могу только лбом об лоб'),
                                  ('Хуем об хуй','Лбом об лоб')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
                self.assertEqual(result['edits'][0]['basis'],'contextual_contact_euphemism')
        lines=[line('Я могу тока хуй'),line('об хуй')]
        lines[0]['box']=[0,0,180,30];lines[1]['box']=[40,34,140,64]
        plans=plan_edits(lines,allow_model=False)
        self.assertEqual([r['expected'] for r in plans],['Я могу тока лбом','об лоб'])
        self.assertTrue(all(not r['unresolved'] for r in plans))

    def test_terminal_marker_preserves_slang_even_in_merged_ocr(self):
        for original in ('я флексер блять','я флексер блядь','яфлексерблять',
                         'я флексерблять','я стримерблять'):
            with self.subTest(original=original):
                expected='я стример блин' if 'стример' in original else 'я флексер блин'
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
        result=plan_edits([line('хуле ты мне сделаешь'),line('я флексер длять',{'длять':'блять'})],allow_model=False)
        self.assertEqual([r['expected'] for r in result],['что ты мне сделаешь','я флексер блин'])

    def test_unresolved_merged_marker_cannot_replace_unknown_clean_prefix(self):
        calls=[]
        original='я абракадабраслэнгблять'
        def runner(*args,**kwargs):
            calls.append(args)
            return {'text':'{"1":"запутаюсь"}'}
        result=plan_edits([line(original)],runner=runner)[0]
        self.assertTrue(result['unresolved'])
        self.assertEqual(result['expected'],original)
        self.assertFalse(calls)

    def test_contextual_morphology_and_idioms(self):
        for original,expected in (
                ('Я хуею','Я в шоке'),('Мы хуеем','Мы в шоке'),
                ('Ты охуеваешь','Ты обалдеваешь'),('Они ахуевают','Они обалдевают'),
                ('Он охуевший человек','Он обалдевший человек'),
                ('Долбаёбы','Дуралеи'),('К долбоёбам','К дуралеям'),
                ('В рот ебал','Да ну его'),('Я в рот это ебал','Да ну это'),
                ('Это долбоёб','Это болван'),('Это хуёвый день','Это паршивый день'),
                ('Блядь','Блин'),('Он наебывает людей','Он обманывает людей'),
                ('Я заебусь работать','Я устану работать')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertFalse(result['unresolved'])
                self.assertEqual(result['expected'],expected)

    def test_greeting_case_direction_and_intensifier_rewrite(self):
        for original,expected in (
                ('Дарова уебки','Дарова, придурки'),('Привет уёбок','Привет, придурок'),
                ('К уебкам','К придуркам'),('С уебками','С придурками'),
                ('Нет уебков','Нет придурков'),('Вижу уебков','Вижу придурков'),
                ('Уебок','Придурок'),('Пошёл нахуй','Пошёл прочь'),
                ('Вот это охуенно','Вот это круто'),('Ебать как громко','Ого как громко'),
                ('Вот это блять внезапно','Вот это же внезапно'),
                ('ЕБАТЬ ТУЛЮСЮ!','ВОТ ЭТО ДА!'),('Ебать ту Люсю!','Вот это да!')):
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])
        result=plan_edits([line('нахуй отсюда'),line('Уйди')],allow_model=False)
        self.assertEqual(result[0]['expected'],'прочь отсюда')
        self.assertFalse(result[0]['unresolved'])

    def test_valid_model_negative_cache_is_bounded_and_context_specific(self):
        from unittest.mock import patch
        calls=[]
        def runner(prompt,timeout):
            calls.append(prompt)
            return {'text':'{"1":[]}'}
        cache={}
        with patch('line_semantic._known_contextual',return_value=None):
            for _ in range(4):
                result=plan_edits([line('мне похуй')],runner=runner,proposal_cache=cache)[0]
                self.assertTrue(result['unresolved'])
            self.assertEqual(len(calls),2)
            plan_edits([line('ему похуй')],runner=runner,proposal_cache=cache)
            self.assertEqual(len(calls),3)

    def test_transport_failure_is_not_cached_as_a_valid_model_hold(self):
        from unittest.mock import patch
        calls=[]
        def runner(prompt,timeout):
            calls.append(prompt)
            raise RuntimeError('unavailable')
        cache={}
        with patch('line_semantic._known_contextual',return_value=None):
            for _ in range(3):
                self.assertTrue(plan_edits([line('мне похуй')],runner=runner,proposal_cache=cache)[0]['unresolved'])
        self.assertEqual(len(calls),3)
        self.assertFalse(cache)

    def test_unknown_role_is_held_without_batch_or_full_line_model_call(self):
        from unittest.mock import Mock
        runner=Mock(return_value={'text':'{"1":"обнять"}'})
        result=plan_edits([line('он переебал всех')],runner=runner)[0]
        self.assertTrue(result['unresolved'])
        runner.assert_not_called()

    def test_indifference_uses_the_preposition_from_the_following_row(self):
        result=plan_edits([line('мне похуй'),line('на это')],allow_model=False)
        self.assertEqual([x['expected'] for x in result],['мне плевать','на это'])

    def test_clean_neighbor_spacing_restored_when_row_is_rendered(self):
        from line_semantic import apply_line_edits
        text='какой жеты еблан'
        source={'text':text,'words':[{'text':'какой','start':0,'end':5},
            {'text':'же','start':6,'end':8},{'text':'ты','start':8,'end':10},
            {'text':'еблан','start':11,'end':16}]}
        self.assertEqual(apply_line_edits(source,[{'start':11,'end':16,'replacement':'болван'}]),'какой же ты болван')

    def test_entire_idiom_is_replaced(self):
        result = plan_edits([line('В РОТ ЕГО ЕБАТЬ')], allow_model=False)[0]
        self.assertEqual(result['expected'], 'ДА ЧТО Ж ТАКОЕ')
        self.assertEqual(result['edits'][0]['start'], 0)
        self.assertEqual(result['edits'][0]['end'], len('В РОТ ЕГО ЕБАТЬ'))

    def test_two_lines_keep_clean_words_and_grammatical_cases(self):
        originals = ['ЕСЛИ ТЫ ПОЧУВСТВУЕШЬ СЕБЯ ДОЛБОЁБОМ', 'ТО ВСПОМНИ ЕБЛАНОВ']
        result = plan_edits([line(s) for s in originals], allow_model=False)
        self.assertEqual(result[0]['expected'], 'ЕСЛИ ТЫ ПОЧУВСТВУЕШЬ СЕБЯ БОЛВАНОМ')
        self.assertEqual(len(result[1]['edits']), 1)
        self.assertTrue(result[1]['expected'].startswith('ТО ВСПОМНИ '))
        self.assertFalse(profanity_spans(result[1]['expected']))

    def test_alias_preserves_source_offsets(self):
        result = plan_edits([line('заибався :(', {'заибався': 'заебался'})], allow_model=False)[0]
        self.assertEqual(result['expected'], 'устал :(')
        self.assertEqual(result['edits'][0]['end'], len('заибався'))

    def test_model_cannot_return_another_profanity(self):
        result = plan_edits([line('тебя ебать')], runner=lambda *a, **k: {'text':'{"1":"пизда"}'})[0]
        self.assertEqual(result['expected'],'тебя шпёхать')
        self.assertFalse(profanity_spans(result['expected']))

    def test_missing_ocr_whitespace_is_restored_at_edited_boundary(self):
        from line_semantic import apply_line_edits
        source = {'text': 'Тыебанутый?', 'words': [
            {'text': 'Ты', 'start': 0, 'end': 2},
            {'text': 'ебанутый', 'start': 2, 'end': 10}]}
        edits = [{'start': 2, 'end': 10, 'replacement': 'чокнутый'}]
        self.assertEqual(apply_line_edits(source, edits), 'Ты чокнутый?')

    def test_full_idiom_keeps_original_punctuation(self):
        original = 'Ёбаный стыд...'
        result = plan_edits([line(original)], allow_model=False)[0]
        self.assertEqual(result['expected'], 'Какой стыд...')

    def test_clean_line_is_unchanged(self):
        result = plan_edits([line('Хлеб и чёрный чай')], allow_model=False)[0]
        self.assertEqual(result['expected'], 'Хлеб и чёрный чай')
        self.assertFalse(result['edits'])

    def test_indefinite_hyphenated_pronoun_preserves_plural_agreement(self):
        result=plan_edits([line('Какие-то пидорасы')],allow_model=False)[0]
        self.assertEqual(result['expected'],'Какие-то мерзавцы')
        self.assertFalse(result['unresolved'])

    def test_prefixed_verbs_preserve_meaning_and_ending(self):
        for original,expected in [('Балкон разъебали','Балкон разбили'),
                                  ('Ну попизди мне тут','Ну рассказывай мне тут')]:
            with self.subTest(original=original):
                result=plan_edits([line(original)],allow_model=False)[0]
                self.assertEqual(result['expected'],expected)
                self.assertFalse(result['unresolved'])


if __name__ == '__main__':
    unittest.main()
