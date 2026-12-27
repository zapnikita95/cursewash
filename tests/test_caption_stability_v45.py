from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from video_sticker import (_AnimationCaptionStabilizer as Stabilizer,
                           _caption_features,_same_caption,_carry_bright_caption)


def caption(bg,text='ПИЗДЕЦ'):
    im=Image.new('RGBA',(260,80),bg)
    font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',36)
    ImageDraw.Draw(im).text((15,12),text,font=font,fill='white',stroke_width=2,stroke_fill='black')
    return im


def test_stationary_caption_on_changing_background():
    a=np.asarray(caption((20,35,65,255)))
    b=np.asarray(caption((95,55,25,255)))
    clean=np.asarray(caption((20,35,65,255),'КАПЕЦ'))
    assert _same_caption(_caption_features(a),_caption_features(b))
    assert not _same_caption(_caption_features(a),_caption_features(clean))
    out=_carry_bright_caption(a,b,clean)
    assert out is not None
    assert np.array_equal(out[0],b[0])
    assert not np.array_equal(out,a)


def test_unrelated_recognition_does_not_end_track():
    anchor={'box':(10,10,200,50),'identity':frozenset({'пиздец'})}
    report={'recognized':['Привет'], 'recognized_boxes':[{'text':'Привет','box':[0,60,60,79]}]}
    assert not Stabilizer._conflicting_clean_read(report,anchor)
    report['recognized_boxes']=[{'text':'Привет','box':[10,10,200,50]}]
    assert Stabilizer._conflicting_clean_read(report,anchor)


def test_transfer_updates_diagnostics_without_external_state():
    record={'text':'мат','normalized':'мат','box':[10,10,100,50]}
    donor={'records':[record], 'rewritten':[dict(record,replacement='текст')], 'verified':True}
    report={'censored':[],'rewritten':[],'rewrite_diagnostics':{}}
    Stabilizer._transfer_report(report,record['box'],donor,0,1,(120,60))
    assert report['rewrite_diagnostics']=={'detected':1,'rewritten':1}
    assert report['rewritten'][0]['temporal_source_frame']==1
