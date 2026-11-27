"""Validation des uploads : contenu réel, limites et noms de stockage contrôlés."""
from dataclasses import dataclass,field
from hashlib import sha256
from pathlib import Path
import io
import re
import unicodedata

from PIL import Image,ImageOps
import pymupdf

from maintidoc.config import PROJECT_ROOT

# Contexte serveur de démonstration : aucune valeur provenant d'un widget ou du modèle.
DEMO_GROUPS=('academic-demo',)


@dataclass(frozen=True)
class UISettings:
    max_pdf_bytes:int=20*1024*1024
    max_pdf_pages:int=40
    max_image_bytes:int=10*1024*1024
    max_image_pixels:int=16_000_000
    upload_root:Path=field(default_factory=lambda:PROJECT_ROOT/'data/ui_uploads',repr=False)


MESSAGES={
 'invalid_pdf':'Le fichier ne contient pas un PDF lisible et non chiffré.',
 'pdf_size':'Le PDF est vide ou dépasse la taille autorisée.',
 'pdf_pages':'Le PDF dépasse la limite de pages autorisée.',
 'pdf_no_evidence':'Le PDF ne contient aucun élément exploitable par le pipeline actuel.',
 'pdf_geometry':'Une page présente des dimensions non prises en charge.',
 'invalid_image':'L’image ne peut pas être décodée. Utilisez PNG, JPEG ou WebP.',
 'image_size':'L’image est vide ou dépasse la taille autorisée.',
 'image_pixels':'L’image dépasse le nombre de pixels autorisé.',
 'empty_question':'Saisissez une question avant de lancer la recherche.',
 'question_size':'La question est trop longue (1 200 caractères maximum).',
 'document_unavailable':'Ce document n’est pas accessible dans le contexte de démonstration.',
 'database_unavailable':'PostgreSQL n’est pas joignable. Vérifiez que la base locale est démarrée, puis réessayez.',
 'ollama_unavailable':'Ollama n’est pas joignable. Vérifiez le service local, puis réessayez.',
 'models_unavailable':'Un modèle local requis n’est pas disponible ou ne correspond pas à la configuration.',
 'processing_busy':'Un traitement documentaire est déjà en cours. Attendez sa fin avant de réessayer.',
 'model_timeout':'Le modèle n’a pas terminé dans le délai prévu. Réessayez avec une question plus courte.',
 'source_unavailable':'Cette source ou son fichier d’origine n’est plus accessible.',
 'index_failed':'L’indexation n’a pas abouti. Les étapes et caches terminés sont conservés pour une reprise explicite.',
 'processing_failed':'La recherche n’a pas abouti. Vérifiez les services locaux et réessayez.',
 'unsafe_storage':'Le fichier ne peut pas être enregistré dans le répertoire autorisé.',
}


class UIError(ValueError):
    def __init__(self,code):
        self.code=code if code in MESSAGES else 'processing_failed'
        super().__init__(MESSAGES[self.code])


def safe_title(filename):
    name=unicodedata.normalize('NFKC',str(filename).replace('\\','/').rsplit('/',1)[-1])
    name=''.join(c for c in name if c.isprintable()).strip(' .')[:120]
    return name or 'Document PDF'


def validate_pdf_upload(data,filename,settings=None):
    settings=settings or UISettings()
    if not isinstance(data,bytes) or not 0<len(data)<=settings.max_pdf_bytes:raise UIError('pdf_size')
    if not data.lstrip().startswith(b'%PDF-'):raise UIError('invalid_pdf')
    try:
        with pymupdf.open(stream=data,filetype='pdf') as pdf:
            if not pdf.is_pdf or pdf.needs_pass or not pdf.page_count:raise UIError('invalid_pdf')
            if pdf.page_count>settings.max_pdf_pages:raise UIError('pdf_pages')
            for page in pdf:
                rect=page.rect
                if rect.is_empty or max(rect.width,rect.height)>2000 or rect.get_area()>2_000_000:raise UIError('pdf_geometry')
            pages=pdf.page_count
    except UIError:raise
    except Exception:raise UIError('invalid_pdf') from None
    return {'fingerprint':sha256(data).hexdigest(),'title':safe_title(filename),'pages':pages,'bytes':len(data)}


def validate_image_upload(data,settings=None):
    settings=settings or UISettings()
    if not isinstance(data,bytes) or not 0<len(data)<=settings.max_image_bytes:raise UIError('image_size')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {'PNG','JPEG','WEBP'}:raise UIError('invalid_image')
            if image.width*image.height>settings.max_image_pixels:raise UIError('image_pixels')
            dimensions=list(image.size);extension={'PNG':'png','JPEG':'jpg','WEBP':'webp'}[image.format]
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            preview=ImageOps.exif_transpose(image).convert('RGB')
            preview.thumbnail((640,480))
            output=io.BytesIO();preview.save(output,format='PNG');preview.close()
    except UIError:raise
    except Image.DecompressionBombError:raise UIError('image_pixels') from None
    except Exception:raise UIError('invalid_image') from None
    return {'fingerprint':sha256(data).hexdigest(),'bytes':len(data),'dimensions':dimensions,'extension':extension,'preview':output.getvalue()}


def controlled_path(root,*parts):
    root=Path(root).resolve()
    path=root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):raise UIError('unsafe_storage')
    return path


def store_pdf(data,details,settings):
    digest=details['fingerprint']
    if not re.fullmatch('[a-f0-9]{64}',digest):raise UIError('unsafe_storage')
    path=controlled_path(settings.upload_root,'pdf',digest,'document.pdf')
    if path.exists() and sha256(path.read_bytes()).hexdigest()!=digest:raise UIError('unsafe_storage')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():path.write_bytes(data)
    return path


def validate_question(question):
    if not isinstance(question,str) or not question.strip():raise UIError('empty_question')
    if len(question)>1200:raise UIError('question_size')
    return question.strip()
