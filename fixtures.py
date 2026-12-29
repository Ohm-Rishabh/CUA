"""Generate paired desktop screens + synthetic spoken requests. No screen or microphone access."""
from pathlib import Path
import subprocess, json, wave
from PIL import Image,ImageFont,ImageDraw
root=Path(__file__).resolve().parent/'fixtures'
root.mkdir(exist_ok=True)
font='/System/Library/Fonts/Supplemental/Arial'
def render(i,selected):
    im=Image.new('RGB',(1440,900),'#f8f9fb'); d=ImageDraw.Draw(im)
    def label(x,y,s,size=21,color='#283444',bold=False):
        d.text((x,y),s,fill=color,font=ImageFont.truetype(font+(' Bold' if bold else '')+'.ttf',size))
    d.rectangle((0,0,244,900),fill='#192a3d'); label(30,35,'WORKSPACE',23,'white',True)
    for j,s in enumerate(['Overview','Projects','Activity','Team','Schedules','Settings']):
        if j==1: d.rounded_rectangle((16,105+j*55,225,149+j*55),8,fill='#2c5076')
        label(34,115+j*55,s,21,'white')
    label(290,35,'Projects',36,bold=True); label(290,91,'All projects    /    Current quarter',19)
    d.rounded_rectangle((1150,43,1390,95),10,fill='#2847a4');label(1187,56,'Export selected',23,'white',True)
    cols=[310,605,817,1030,1230]
    for x,s in zip(cols,['PROJECT','OWNER','CITY','STATUS','PHASE']): label(x,162,s,17,'#525d70',True)
    data=[['Cedar','Maya','Boston','Active','Review'],['Aster','Nora','London','Paused','Testing'],['Falcon','David','Seattle','Pending','Design'],['Birch','Jonas','Paris','Active','Research'],['Quartz','Helen','Berlin','Paused','Release'],['Maple','Rita','Denver','Pending','Review'],['Lunar','Ravi','Austin','Active','Design'],['Willow','Alice','Dublin','Pending','Testing']]
    for j,row in enumerate(data):
        y=202+j*77
        d.rounded_rectangle((285,y,1390,y+70),8,fill='#cae3ff' if j==selected else 'white',outline='#2073cd' if j==selected else '#e2e6eb',width=3 if j==selected else 1)
        for k,(x,s) in enumerate(zip(cols,row)):label(x,y+19,s,24,'#1c2a41',k==0)
    im.save(root/f'{i:02}.png');return data[selected]
if __name__=='__main__':
    with (root/'cases.jsonl').open('w') as out:
        for p,(col,prompt,delegate) in enumerate([
            (0,'What is the name of the project highlighted in blue? Say just the name.',False),
            (1,'Read the owner of the highlighted project. Just say their name.',False),
            (2,'Which city is in the blue row? Answer with the city only.',False),
            (0,'Create a calendar event for Friday at noon. Use the name of the highlighted project as the event title.',True),
            (2,'Look up the current weather for the city in the highlighted row and save the forecast to a file.',True),
            (0,'Export the highlighted project to a spreadsheet named after that project.',True)]):
            wav=f'{p:02}.wav';aiff=root/'voice.aiff'
            subprocess.run(['say','-v','Samantha','-r','165','-o',str(aiff),prompt],check=True)
            subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(aiff),'-ac','1','-ar','16000','-c:a','pcm_s16le',str(root/wav)],check=True);aiff.unlink()
            with wave.open(str(root/wav)) as w: assert w.getnframes()>16000 and w.getframerate()==16000 and w.getnchannels()==1 and w.getsampwidth()==2
            for j in range(2):
                i=2*p+j; row=render(i,(p*3+1+j*5)%8)
                print(json.dumps(dict(id=f'case_{i:02}',wav=wav,image=f'{i:02}.png',target=row[col],delegate=delegate,prompt=prompt)),file=out)
