"""Manuel fictif reproductible P7 : aucun contenu constructeur ni image externe."""
from pathlib import Path
from hashlib import sha256
import io,json
import pymupdf
from PIL import Image,ImageDraw
from maintidoc.config import PROJECT_ROOT as ROOT

OUT=ROOT/'data/raw/maintenance_synthetique_aur42.pdf'
NAVY=(.06,.15,.24);GREEN=(.08,.47,.39);GRAY=(.36,.42,.47)


def make():
    OUT.parent.mkdir(parents=True,exist_ok=True)
    if OUT.exists():
        assets=ROOT/"data/p7_demo";assets.mkdir(parents=True,exist_ok=True)
        with pymupdf.open(OUT) as existing:
            for page_number,name in [(1,"diagram_original.png"),(2,"ambiguous_illustration.png")]:
                target=assets/name
                if not target.exists():
                    xref=existing[page_number].get_images()[0][0]
                    target.write_bytes(existing.extract_image(xref)["image"])
        return OUT
    document=pymupdf.open()
    def page(title,number):
        p=document.new_page(width=595,height=842)
        p.draw_rect((0,0,595,112),fill=NAVY,color=None)
        p.insert_text((42,42),'MAINTiDOC / LABORATOIRE FICTIF',fontsize=10,color=(.75,.85,.86))
        p.insert_text((42,78),title,fontsize=21,fontname='hebo',color=(1,1,1))
        p.insert_text((42,805),f'SYNTHETIQUE - aucune machine reelle - usage pedagogique | {number}/3',fontsize=9,color=GRAY)
        return p
    def text(p,rect,value,size=11,color=NAVY):
        left=p.insert_textbox(rect,value,fontsize=size,fontname='helv',color=color,lineheight=1.45)
        assert left>=0,'Text does not fit'
    p=page('Manuel de maintenance AUR-42',1)
    text(p,(42,135,553,205),'DOCUMENT SYNTHETIQUE - REVISION 1.0\nStation de circulation fictive AUR-42. Les valeurs ci-dessous sont inventees pour evaluer un assistant documentaire. Ce document ne constitue aucune instruction sur un equipement reel.')
    text(p,(42,222,553,280),'1. Perimetre et identification\nAUR-42 comporte un reservoir R1, une pompe P1, un moteur M1 et un filtre F1. Le fluide pedagogique est de l\'eau simulee. Le moteur M1 fonctionne sous 24 V continu.')
    p.insert_text((42,312),'Table 1: Caracteristiques fictives de la station AUR-42',fontsize=11,fontname='hebo',color=NAVY)
    rows=[['Parametre','Valeur','Unite'],['Tension moteur M1','24','V continu'],['Debit nominal','12','L/min'],['Pression nominale','2.5','bar'],['Pression maximale de service','3.0','bar'],['Temperature du fluide','15 a 35','degres C'],['Controle visuel simule','100','heures']]
    x=[42,322,430,553];top=334;h=37
    for i,row in enumerate(rows):
        p.draw_rect((x[0],top+i*h,x[-1],top+(i+1)*h),color=(.65,.71,.74),fill=(.91,.95,.95) if i==0 else None,width=.6)
        for xx in x[1:-1]:p.draw_line((xx,top+i*h),(xx,top+(i+1)*h),color=(.65,.71,.74),width=.6)
        for j,value in enumerate(row):p.insert_text((x[j]+9,top+i*h+23),value,fontsize=10,fontname='hebo' if i==0 else 'helv',color=NAVY)
    text(p,(42,625,553,730),'Lecture du tableau : la pression nominale de 2.5 bar est distincte du plafond de service de 3.0 bar. Ces valeurs fictives ne doivent pas etre extrapolees a une autre machine. Aucune pression de tarage de soupape ni viscosite d\'huile n\'est documentee.')
    p=page('Schema et flux documentaire',2)
    text(p,(42,138,553,206),'2. Circuit fictif\nLe schema presente le trajet simule R1 vers P1, puis F1 et retour R1. M1 est accouple a P1 par la liaison mecanique en pointilles. Les fleches indiquent le sens du flux, sans diagnostic de panne.')
    image=Image.new('RGB',(1000,530),'white');draw=ImageDraw.Draw(image)
    boxes={'R1 / RESERVOIR':(60,170,260,320),'P1 / POMPE':(385,170,585,320),'F1 / FILTRE':(720,170,930,320),'M1 / MOTEUR 24 V':(385,30,585,110)}
    for label,box in boxes.items():
        draw.rounded_rectangle(box,radius=12,fill='#e9f3f1',outline='#173449',width=4)
        draw.text((box[0]+16,(box[1]+box[3])//2-8),label,fill='#173449',font_size=22)
    def arrow(a,b):
        draw.line((a,b),fill='#167d68',width=7);draw.polygon([(b[0],b[1]),(b[0]-15,b[1]-10),(b[0]-15,b[1]+10)],fill='#167d68')
    arrow((260,245),(385,245));arrow((585,245),(720,245))
    draw.line([(825,320),(825,430),(160,430),(160,320)],fill='#167d68',width=7)
    draw.polygon([(160,320),(150,340),(170,340)],fill='#167d68')
    for y in range(115,170,12):draw.line((485,y,485,y+6),fill='#63768a',width=4)
    draw.text((325,460),'CIRCUIT SIMULE / AUCUNE MACHINE REELLE',fill='#173449',font_size=23)
    buffer=io.BytesIO();image.save(buffer,format='PNG');diagram=buffer.getvalue()
    p.insert_image((42,230,553,501),stream=diagram)
    p.insert_text((42,527),'Figure 1: Circuit AUR-42 - R1, P1, F1 et moteur M1.',fontsize=11,fontname='hebo',color=NAVY)
    text(p,(42,565,553,710),'Legende originale : R1 = reservoir ; P1 = pompe ; F1 = filtre ; M1 = moteur. Le moteur se situe au-dessus de P1. Le retour du filtre vers R1 passe en bas du schema. Le schema illustre des connexions, pas les dimensions physiques des composants.')
    p=page('Illustrations et exercice de suivi',3)
    text(p,(42,135,553,246),'3. Procedure illustrative dans le simulateur\nEtape A : ouvrir la fiche AUR-42 du simulateur, sans connexion a un equipement.\nEtape B : relever la pression affichee et la comparer a la pression nominale du Tableau 1.\nEtape C : consigner un ecart dans le compte rendu pedagogique ; ne produire aucune commande physique.')
    # Maquette visuelle volontairement non identifiable, pas une photographie de materiel reel.
    photo=Image.new('RGB',(600,230),'#d9dde0');d=ImageDraw.Draw(photo)
    d.rounded_rectangle((165,55,445,180),radius=58,fill='#7b858e',outline='#515b64',width=7)
    d.rectangle((135,90,185,145),fill='#68737d');d.rectangle((425,90,485,145),fill='#68737d')
    b=io.BytesIO();photo.save(b,format='PNG');ambiguous=b.getvalue()
    p.insert_image((70,285,525,460),stream=ambiguous)
    p.insert_text((42,490),'Figure 2: Maquette ambiguë sans plaque ni reference lisible.',fontsize=11,fontname='hebo',color=NAVY)
    text(p,(42,525,553,625),'Cette illustration est generee par dessin, et non une photographie constructeur. Elle ne permet pas d\'identifier la machine, de diagnostiquer un defaut ou d\'attribuer une pression. Pour une identification, demander une reference et une vue legendee.')
    text(p,(42,655,553,750),'Provenance : creation originale MAINTiDOC P7-A, sans asset tiers.\nConditions : jeu de demonstration fictif, aucune homologation ni garantie. Licence CC0-1.0 approuvee. Aucun fabricant ni modele reel n\'est represente.',size=10)
    document.set_metadata({'title':'Manuel synthetique AUR-42 - demonstration MAINTiDOC','author':'Projet academique MAINTiDOC','subject':'Synthetic fictional maintenance fixture, not manufacturer documentation','producer':'PyMuPDF '+pymupdf.VersionBind,'keywords':'synthetic, fictional, maintenance, AUR-42'})
    document.save(OUT,garbage=4,deflate=True);document.close()
    assets=ROOT/'data/p7_demo';assets.mkdir(parents=True,exist_ok=True)
    (assets/'diagram_original.png').write_bytes(diagram);(assets/'ambiguous_illustration.png').write_bytes(ambiguous)
    return OUT


if __name__=='__main__':
    path=make()
    print(json.dumps({'path':path.relative_to(ROOT).as_posix(),'sha256':sha256(path.read_bytes()).hexdigest(),'synthetic':True,'third_party_assets':False}))
