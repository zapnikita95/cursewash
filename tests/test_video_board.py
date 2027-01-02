"""Synthetic plane tracking and independent caption-reading checks."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import video_board as board


def _draw(gray, text, origin):
    cv2.putText(gray,text,origin,cv2.FONT_HERSHEY_SIMPLEX,.56,66,1,cv2.LINE_AA)


def _sheet(text='PLAN'):
    gray=np.full((224,350),216,np.uint8)
    # Distinct, reproducible landmarks for feature matching and optical flow.
    rng=np.random.default_rng(123)
    for row in range(8):
        letters=''.join(rng.choice(list('ABCDFGHKQZ26789'),24))
        _draw(gray,letters,(23,24+24*row))
    gray[78:101,120:182]=216
    _draw(gray,text,(126,96))
    return gray


def _rgb(gray):
    return cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)


class BoardTrackingTests(unittest.TestCase):
    def setUp(self):
        self.gray=_sheet()
        box=board._ink_box(self.gray,(124,80,175,100))
        self.assertIsNotNone(box)
        x,y,r,b=box
        layer=np.zeros((b-y,r-x),np.uint8)
        cv2.putText(layer,'OK',(2,b-y-2),cv2.FONT_HERSHEY_SIMPLEX,.4,255,1,cv2.LINE_AA)
        self.word=board._BoardWord(box,'plan','OK',layer,3)
        self.tracker=board.Board(self.gray,[self.word],(0,0,350,224))

    def test_tracks_dark_word_and_leaves_other_lines_live(self):
        self.assertIsNotNone(board._density(self.gray))
        self.assertIsNone(board._density(np.full_like(self.gray,216)))
        x,y,r,b=self.word.box
        for dx,dy in ((0,0),(7,5),(3,2)):
            with self.subTest(offset=(dx,dy)):
                shifted=cv2.warpAffine(self.gray,np.float32([[1,0,dx],[0,1,dy]]),
                                       (350,224),borderValue=216)
                source=_rgb(shifted)
                original=source.copy()
                out,boxes=self.tracker.process(source)
                self.assertEqual(len(boxes),1)
                self.assertTrue(np.array_equal(source,original))
                l,t,u,v=boxes[0]
                self.assertTrue(l<=x+dx<r+dx<=u and t<=y+dy<b+dy<=v)
                changed=np.any(out!=original,axis=2)
                changed[t:v,l:u]=False
                self.assertFalse(changed.any())
                target=out[y+dy:b+dy,x+dx:r+dx,0]
                self.assertLess(target[self.word.layer>180].mean(),165)
                self.assertGreater(target[:,-8:].mean(),200)

    def test_label_change_or_disappearance_invalidates_old_edit(self):
        # Hold registration fixed so the local check has to reject stale text.
        for text in ('MIX','','PLAY'):
            with self.subTest(text=text), patch.object(self.tracker,'locate',return_value=np.eye(3)):
                raw=_rgb(_sheet(text))
                out,boxes=self.tracker.process(raw.copy())
                self.assertEqual(boxes,[])
                self.assertTrue(np.array_equal(out,raw))

    def test_pan_during_one_missed_pose_needs_support_from_nearby_lines(self):
        self.tracker.H=np.eye(3)
        shifted=cv2.warpAffine(self.gray,np.float32([[1,0,13],[0,1,-4]]),
                               (350,224),borderValue=216)
        source=_rgb(shifted)
        with patch.object(self.tracker,'locate',return_value=None):
            out,boxes=self.tracker.process(source)
            self.assertEqual(len(boxes),1)
            x,y,r,b=self.word.box
            self.assertTrue(np.any(out[y-4:b-4,x+13:r+13]!=source[y-4:b-4,x+13:r+13]))
            # The same isolated glyphs in an unrelated scene are not enough.
            blank=np.full_like(source,216)
            blank[y-4:b-4,x+13:r+13]=source[y-4:b-4,x+13:r+13]
            untouched,boxes=self.tracker.process(blank)
            self.assertFalse(boxes)
            self.assertTrue(np.array_equal(untouched,blank))

    def test_identity_is_lost_at_cut_and_reacquired_on_return(self):
        raw=_rgb(self.gray)
        first,boxes=self.tracker.process(raw)
        self.assertTrue(boxes)
        empty=np.full_like(raw,190)
        out,boxes=self.tracker.process(empty.copy())
        self.assertEqual(boxes,[])
        self.assertTrue(np.array_equal(out,empty))
        self.assertIsNone(self.tracker.H)
        again,boxes=self.tracker.process(raw)
        self.assertTrue(boxes)
        np.testing.assert_allclose(again,first,atol=2)

    def test_fallback_obscures_both_ends_and_preserves_neighboring_lines(self):
        self.word.layer=None
        raw=_rgb(self.gray)
        out,boxes=self.tracker.process(raw.copy())
        self.assertEqual(len(boxes),1)
        x,y,r,b=self.word.box
        for edge in (slice(x,x+8),slice(r-8,r)):
            self.assertLess(raw[y:b,edge].min(),110)
            self.assertGreater(out[y:b,edge].min(),155)
        np.testing.assert_array_equal(raw[:y-5],out[:y-5])
        np.testing.assert_array_equal(raw[b+5:],out[b+5:])

    def test_foreground_and_glare_are_never_painted_over(self):
        cover=np.s_[78:104,139:151]
        for color in ((242,108,46),(9,9,9),(230,183,169),(255,255,255)):
            with self.subTest(color=color), patch.object(self.tracker,'locate',return_value=np.eye(3)):
                raw=_rgb(self.gray)
                raw[cover]=color
                out,boxes=self.tracker.process(raw.copy())
                self.assertTrue(np.array_equal(out[cover],raw[cover]))
                self.assertTrue(boxes)
                self.assertTrue(np.any(out!=raw))

    def test_out_of_plane_transforms_are_rejected(self):
        self.assertTrue(board._valid(np.eye(3),self.gray.shape))
        for sx,sy in ((-1,1),(1,0.1),(2.5,1),(1,-1)):
            self.assertFalse(board._valid(np.diag([sx,sy,1.]),self.gray.shape))

    def test_reference_registration_requires_distinct_moments(self):
        views=[]
        for i in range(4):
            shifted=cv2.warpAffine(self.gray,np.float32([[1,0,2*i],[0,1,i]]),
                                   (350,224),borderValue=216)
            count,box=board._density(shifted)
            views.append((count,i/2,box,shifted))
        self.assertIsNone(board._references([(n,t/10,b,a) for n,t,b,a in views]))
        _,_,registered=board._references(views)
        self.assertEqual(len(registered),4)
        for aligned in registered[1:]:
            diff=cv2.absdiff(registered[0],aligned)
            self.assertLess(diff[8:-8,8:-8].mean(),2)


class BoardReadingTests(unittest.TestCase):
    def setUp(self):
        self.gray=np.full((160,320),216,np.uint8)
        _draw(self.gray,'PLAN',(22,46))
        _draw(self.gray,'PLAN',(192,98))
        self.first=(20,30,73,50)
        self.second=(190,82,243,102)

    def test_each_position_requires_independent_agreeing_votes(self):
        cases=[(0,'plan','OK',self.first,.91),
               (0,'plan','OK',self.first,.98),
               (1,'plan','OK',self.second,.93),
               (2,'plan','NO',self.first,.96)]
        self.assertEqual(board._words(self.gray,cases,False),[])
        cases.extend([(3,'plan','OK',(21,30,74,50),.94),
                      (3,'plan','OK',self.second,.84)])
        with patch.object(board,'_word_layer') as draw:
            words=board._words(self.gray,cases,False)
            draw.assert_not_called()
        self.assertEqual([w.votes for w in words],[2,2])
        self.assertTrue(all(w.layer is None for w in words))
        self.assertLess(words[0].box[3],words[1].box[1])
        blank=np.full_like(self.gray,216)
        self.assertEqual(board._words(blank,cases,False),[])

    def test_vote_order_cannot_override_a_stronger_reading(self):
        weak=[(i,'play','NO',self.first,.56) for i in (0,1)]
        strong=[(i,'plan','OK',self.first,.94) for i in (2,3,4)]
        for hits in (weak+strong,strong+weak):
            result=board._words(self.gray,hits,False)
            self.assertEqual([w.replacement for w in result],['OK'])
        tie=weak+[(2,'plan','OK',self.first,.56),(3,'plan','OK',self.first,.56)]
        self.assertEqual(board._words(self.gray,tie,False),[])

    def test_single_read_requires_two_strong_crop_confirmations(self):
        cases=[(0,'plan','OK',self.first,.95)]
        for extra,accepted in [(('PLAN',.60),False),(('PLAY',.99),False),(('Plan',.93),True)]:
            with self.subTest(extra=extra), patch('line_ocr.recognize_crop',side_effect=[('plan',.94),extra]):
                words=board._words(self.gray,cases,False,[self.gray,self.gray.copy()])
                self.assertEqual(len(words),int(accepted))
                if accepted:self.assertEqual(words[0].votes,3)

    def test_read_views_rejects_weak_or_incomplete_geometry(self):
        lines=[]
        for score,complete in ((.95,True),(.21,True),(.99,False),(.20,False)):
            word=dict(text='PLAN',box=self.first,start=0,end=4,geometry_complete=complete)
            lines.append(dict(confidence=score,words=[word]))
        plan={'edits':[{'start':0,'end':4,'replacement':'OK'}]}
        with patch('line_ocr._run',return_value=lines), \
             patch('obscene_text.mark_obscene_lines'), \
             patch('line_semantic.plan_edits',return_value=[plan]*4):
            _,candidates=board._read_views([self.gray]*4)
        self.assertGreaterEqual(len(candidates),2)
        self.assertEqual(len({c[0] for c in candidates}),len(candidates))
        self.assertTrue(all(c[1:]==('plan','OK',self.first,.95) for c in candidates))

    def test_fitted_layer_requires_accurate_readback(self):
        ink=np.full((16,25),240,np.uint8)
        for read,accepted in [(('МИР',.38),False),(('МИГ',.99),False),(('мир',.95),True)]:
            with self.subTest(read=read), patch('line_style.fonts',return_value={'Caveat:400'}), \
                 patch('line_style.glyph_mask',return_value=ink), \
                 patch('line_ocr.recognize_crop',return_value=read):
                layer=board._word_layer('МИР',32,12)
                self.assertEqual(layer is not None,accepted)
                if accepted:self.assertEqual(layer.shape,(12,32))
