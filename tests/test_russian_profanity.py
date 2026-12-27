import unittest
from russian_profanity import find_profanity, is_profanity, profanity_spans, use_profanity_level


class RussianProfanityTests(unittest.TestCase):
    def test_active_participle_and_gerund_elongation(self):
        for source in ('ебя','ебааавшийся','ебууущегося','поебёёётся','доёёёёбывающийся','ебааавшись'):
            self.assertEqual(profanity_spans(source),[(0,len(source))],source)
        for source in ('тебя','тебяяяя','себя','себяяя','хлебааавшийся','колебавшийся'):
            self.assertFalse(is_profanity(source),source)
    def test_new_reflexive_and_agent_forms(self):
        for source in ('ебётся','ебёёёётся','отъебиииись','наебщик','наёбщица','мудень','нахера','похерить'):
            with self.subTest(source=source):
                self.assertEqual(profanity_spans(source),[(0,len(source))])
        for source in ('педикюр','педикюрша','педикюрный','колеблется','изобретатель'):
            self.assertFalse(is_profanity(source),source)
        with use_profanity_level('extended'):
            self.assertTrue(is_profanity('хреновина'))
    def test_stretched_forms_and_prefixed_words_have_complete_spans(self):
        for word in ('БЛЯЯЯ','бляяяя','бллляяя','бляядь','выеби','выебу','ахуеете'):
            with self.subTest(word=word):
                self.assertTrue(is_profanity(word))
                self.assertEqual(profanity_spans(word),[(0,len(word))])
        self.assertEqual(profanity_spans('ВЫАХУЕЕТЕ'),[(2,9)])
        self.assertEqual(find_profanity('БЛЯЯЯ БРАТАН\nВЫЕБИ МЕНЯ\nВЫЕБИ МЕНЯ'),
                         ['БЛЯЯЯ','ВЫЕБИ','ВЫЕБИ'])
        for clean in ('бляха','бляшка','выезжаете','выбираете'):
            self.assertFalse(is_profanity(clean))

    def test_elongated_vulgar_root(self):
        for word in ('ЕБААААААТЬ','ебааать','ЕБАТЬ'):
            self.assertEqual(profanity_spans(word),[(0,len(word))])
        for word in ('хлебааать','небесааа','зебра'):
            self.assertFalse(is_profanity(word))

    def test_arbitrary_repeated_letters_preserve_original_full_offsets(self):
        for count in (3,6,37,1000):
            for word in ('ЕБ'+'А'*count+'ТЬ','БЛ'+'Я'*count,'БЛ'+'Я'*count+'ТТЬ',
                         'Н'+'А'*count+'ХУЯ','ПИЗД'+'Е'*count+'Ц'):
                with self.subTest(count=count,word=word[:20]):
                    self.assertTrue(is_profanity(word))
                    self.assertEqual(profanity_spans('! '+word+' ?'),[(2,2+len(word))])
            for word in ('хлеб'+'а'*count+'ть','бл'+'я'*count+'ха','о'+'о'*count+'чень'):
                self.assertFalse(is_profanity(word),word)

    def test_vyeb_productive_family_full_word_spans(self):
        forms=('выебать','выебу','выебешь','выебет','выебем','выебете','выебут',
               'выеби','выебите','выебал','выебала','выебало','выебали','выебав','выебавший',
               'выебанный','выебанная','выебан','выебаны','выебаться','выебусь','выебешься',
               'выебись','выебнувшись','выебнувшийся','выебнуться','выебнулся','выебнулась',
               'выёбывать','выёбываю','выёбывай','выёбывающий','выёбываться','выёбывайся',
               'выёбывающийся','выебоны','выебов')
        for word in forms:
            with self.subTest(word=word):
                self.assertTrue(is_profanity(word))
                self.assertEqual(profanity_spans(word),[(0,len(word))])
        for word in ('выбегать','выбирать','выезжать','выбирать','выехать','выемка','въезжать'):
            self.assertFalse(is_profanity(word),word)

    def test_optional_rough_words_and_thread_isolation(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading
        barrier=threading.Barrier(2)
        def detect(level):
            with use_profanity_level(level):
                barrier.wait(timeout=5)
                return [is_profanity(word) for word in ('срать','CPАТЬ','насрать','жопа','задница','сразу','страх','хуй')]
        with ThreadPoolExecutor(max_workers=2) as pool:
            normal=pool.submit(detect,'standard')
            extended=pool.submit(detect,'extended')
            self.assertEqual(normal.result(),[False]*7+[True])
            self.assertEqual(extended.result(),[True]*5+[False,False,True])
        self.assertFalse(is_profanity('срать'))
        with use_profanity_level('extended'):
            for word in ('дерьмо','срань','сраный','срач','сраные'):
                self.assertTrue(is_profanity(word),word)
            for word in ('срасти','сразу','Дермофития','сращение'):
                self.assertFalse(is_profanity(word),word)

    def test_colloquial_interrogatives_and_neutral_hula(self):
        for word in ('хуле','хули','хуль','хулле','хулли','хулё','хулe'):
            with self.subTest(word=word):
                self.assertTrue(is_profanity(word))
                self.assertEqual(find_profanity(word),[word])
                self.assertEqual(profanity_spans(word),[(0,len(word))])
        for phrase in ('хула','хулить','хулиган','о хуле','к хуле','при хуле','флексер'):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_profanity(phrase))
                self.assertEqual(find_profanity(phrase),[])
                self.assertEqual(profanity_spans(phrase),[])
        self.assertEqual(find_profanity('К хуле, блять, прибегли'),['блять'])

    def test_source_backed_colloquial_variants_and_neutral_lookalikes(self):
        for word in ('пох','похую','похуям','блеать','йопт','йопта','ёптыть'):
            with self.subTest(word=word):
                self.assertEqual(find_profanity(word),[word])
                self.assertTrue(profanity_spans(word))
        self.assertEqual(find_profanity('хуля ты смеёшься?'),['хуля'])
        self.assertEqual(find_profanity('Ушёл, хуля начальство, блять'),['блять'])
        for phrase in ('хуля судьбу','хуля это решение','блеять','похвала','похолодало','хулиган'):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_profanity(phrase))
                self.assertEqual(profanity_spans(phrase),[])

    def test_new_verbal_and_vowel_variants(self):
        for word in ('уебешь','уебете','хуею','охуеваю','долбаёбы','гавно','трахнуть','потрахнул'):
            self.assertTrue(is_profanity(word),word)
            self.assertTrue(profanity_spans(word),word)
        for word in ('страхуешь','подстрахуешь','трахея','трахеит','трахаца','гребешь','гребете','говядина'):
            self.assertFalse(is_profanity(word),word)

    def test_common_roots_and_inflections(self):
        words = ['хуй', 'хуёвый', 'нахуй', 'охуеть', 'хуя', 'пизда',
                 'пиздец', 'распиздяй', 'блядь', 'блять', 'бля',
                 'ебать', 'ёбаный', 'заебали', 'выебнулся', 'ебись',
                 'мудак', 'мудила', 'гандон', 'шлюха', 'сука',
                 'сукин', 'сучка', 'говно', 'говнюк', 'нахер', 'ёб', 'хули',
                 'пидор', 'залупа']
        for word in words:
            with self.subTest(word=word):
                self.assertTrue(is_profanity(word))

    def test_punctuation_case_mixed_scripts_and_transliteration(self):
        for word in ['«ПИЗДЕЦ!»', 'xуй', 'хyй', 'п1зда', 'пиздa',
                     'blyat', 'pizdec', 'khuy', 'yobannyi']:
            with self.subTest(word=word):
                self.assertTrue(is_profanity(word))

    def test_innocent_words(self):
        words = ['хлебать', 'хлеб', 'небо', 'колебания', 'теребить',
                 'потребитель', 'жеребенок', 'ребята', 'серебро',
                 'Херсон', 'херувим', 'мандат', 'мандарин', 'сукно', 'Чебурашка', 'подстрахуй', 'перестрахуй',
                 'сучок', 'хулиган', 'слова', 'привет', 'beautiful', 'страхует', 'страхую', 'гребля', 'жребий', 'истребил']
        for word in words:
            with self.subTest(word=word):
                self.assertFalse(is_profanity(word))

    def test_yobka_stem_and_innocent_words(self):
        for word in ('ёбка','ёбки','заёбка','выёбка','подъёбка','разъёб','подъёб','заёб'):
            self.assertTrue(is_profanity(word),word)
            self.assertTrue(profanity_spans(word),word)
        for word in ('гребка','жеребка','хлебками','скребками','теребка'):
            self.assertFalse(is_profanity(word),word)

    def test_colloquial_derivatives(self):
        for word in ('мудачила', 'ёбобо', 'объебос', 'охреневшего', 'обосрака', 'ёпта'):
            self.assertTrue(is_profanity(word), word)

    def test_ebnut_inflections_and_neutral_homographs(self):
        for word in ('ёбнешься','ёбнется','ёбнемся','ёбнет','ёбнули','съебнётся'):
            self.assertTrue(is_profanity(word),word)
            self.assertTrue(profanity_spans(word),word)
        for word in ('хлебнешь','гребнешь','скребнешь','жеребёнок'):
            self.assertFalse(is_profanity(word),word)

    def test_alternating_verb_stems(self):
        for word in ('отпизжу','спизжу','пизженный','заебошить','уебошу','ёбошит'):
            self.assertTrue(is_profanity(word),word)
            self.assertTrue(profanity_spans(word),word)
        for word in ('хлебошейка','хлебопечка','гребешок','переезжу'):
            self.assertFalse(is_profanity(word),word)

    def test_prefixed_noun_variants_do_not_include_neutral_place_names(self):
        for word in ('уебок','УЁБОК','выёбок','подъёбок'):
            self.assertTrue(is_profanity(word),word)
        for word in ('Чебоксары','чебоксарский','гребок','хлебок'):
            self.assertFalse(is_profanity(word),word)

    def test_find_surface_forms(self):
        self.assertEqual(find_profanity('Привет, бля! Ну пиздец.'), ['бля', 'пиздец'])
        self.assertFalse(is_profanity(''))

    def test_multiple_merged_and_accented_spans(self):
        for text, expected in [('ДАБЛЯТЬИДИТЕНАХУЙ',['БЛЯТЬ','НАХУЙ']),('блядь нахуй',['блядь','нахуй']),('бля́дь',['бля́дь']),('ﬂблядь',['блядь'])]:
            with self.subTest(text=text):
                self.assertEqual([text[a:b] for a,b in profanity_spans(text)], expected)

    def test_vulgar_compounds_and_neutral_similar_words(self):
        for word in ('ебланище', 'хуекрылый', 'пиздохлюп', 'блять',
                     'долбоёб', 'долбоебина', 'мудоеб', 'херогрыз', 'хероплет',
                     'хреногрыз', 'херня', 'херовый', 'гондон', 'педераст',
                     'пиздоблядство', 'залупоглазие', 'хуепутало', 'мудозвон'):
            self.assertTrue(is_profanity(word), word)
        for word in ('спермобак', 'спермобака', 'СПЕРМОБАКОМ', 'спермоглот',
                     'спермоед', 'спермослив', 'спермоприёмник'):
            self.assertTrue(is_profanity(word), word)
            self.assertEqual([word[a:b].lower() for a,b in profanity_spans(word)], ['спермо'])
        for word, prefix in [('жополиз','жопо'),('жопорукий','жопо'),
                             ('сраколиз','срако'),('дрочегон','дроче')]:
            self.assertTrue(is_profanity(word), word)
            self.assertEqual([word[a:b] for a,b in profanity_spans(word)], [prefix])
        for word in ('небопизд','хулиганпизда','употреблятьпизда'):
            self.assertTrue(is_profanity(word),word)
            self.assertEqual([word[a:b] for a,b in profanity_spans(word)], ['пизд' if word=='небопизд' else 'пизда'])
        for word in ('сперма', 'сперматозоид', 'спермограмма', 'спермобактерия', 'трахаца',
                     'мандала', 'мандолина', 'Мандельштам', 'мандарин', 'мандат',
                     'хлебопечка', 'херувим', 'Херсон', 'хулиган', 'страхующий', 'мудрость',
                     'употребление', 'употреблять', 'погребальный', 'гребень'):
            self.assertFalse(is_profanity(word), word)


if __name__ == '__main__':
    unittest.main()
