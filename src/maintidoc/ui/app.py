"""Présentation française : contenu non fiable affiché comme texte, état propre à la session."""
import html
import re
from uuid import uuid4

import streamlit as st

from .service import UIService
from .uploads import MESSAGES,UIError,validate_image_upload,validate_question

STYLES='''
<style>
.stApp {background:#f5f7fa;}
[data-testid="stSidebar"] {background:#eaf0f5;border-right:1px solid #d6e0e9;}
.stMainBlockContainer {max-width:1140px;padding-top:5rem;padding-bottom:2rem;}
h1 {color:#10263e;letter-spacing:-.055em;font-weight:750;}
h2,h3 {color:#172f49;letter-spacing:-.025em;}
[data-testid="stChatMessage"] {background:#fff;border:1px solid #e0e7ee;border-radius:14px;padding:1.15rem;margin-bottom:.8rem;}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {background:#edf3f7;}
[data-testid="stExpander"] {background:#fff;border-radius:10px;}
[data-testid="stMetricLabel"] {color:#526579;}
[data-testid="stMetricValue"] {color:#10263e;font-size:1.25rem;}
[data-testid="stFileUploaderDropzone"] {border-radius:10px;}
.stButton>button {border-radius:9px;font-weight:600;}
@media(max-width:700px){.stMainBlockContainer{padding-top:5rem;padding-left:1rem;padding-right:1rem;}h1{font-size:2rem;}}
</style>
'''


def plain(value):
    """Échapper HTML et syntaxe Markdown, dont images/liens distants injectés."""
    text=html.escape(str(value),quote=False)
    return re.sub(r'([\\`*_{}\[\]()#!|>])',r'\\\1',text)


def text(value):st.markdown(plain(value),unsafe_allow_html=False)


@st.cache_resource(show_spinner=False)
def get_service():return UIService()


def initialize_session():
    defaults={'history':[],'pending_request':None,'upload_epoch':0,'image_epoch':0,'index_result':None}
    for key,value in defaults.items():
        if key not in st.session_state:st.session_state[key]=value


def reset_session():
    st.session_state.history=[]
    st.session_state.pending_request=None
    st.session_state.index_result=None
    st.session_state.image_epoch+=1
    st.session_state.upload_epoch+=1


def progress_label(event):
    stage=event.get('stage')
    if stage=='duplicate':return 'Empreinte reconnue : document déjà indexé, aucun calcul de modèle relancé.'
    if stage=='ingestion':
        return (f"Extraction terminée : {event['pages']} pages, {event['text_chunks']} passages." if event.get('status')=='complete' else 'Extraction du PDF : texte, figures et tableaux…')
    if stage=='qwen_descriptions':return f"Description visuelle traitée · page {event['page']} · "+('cache réutilisé' if event.get('cached') else 'nouvelle description')
    if stage=='bge_embeddings':return f"Indexation du texte : {event['completed']} / {event['total']} vecteurs calculés."
    if stage=='clip_embeddings':return f"Indexation visuelle : {event['completed']} / {event['total']} vecteurs calculés."
    return 'Recherche des preuves et préparation de la réponse…'


def render_sources(service,message):
    result=message['result']
    if not result['response']['citations']:return
    try:cards=service.sources(result,message['document_id'])
    except UIError as exc:
        st.warning(str(exc));return
    with st.expander(f"Sources documentaires · {len(cards)}",expanded=True):
        st.caption('Consultez les extraits et les originaux : une citation valide ne garantit pas chaque affirmation.')
        for index,card in enumerate(cards,1):
            with st.container(border=True):
                text(f"{index}. {card['document_title']} · page {card['page']}")
                st.caption({'text':'Passage original','table':'Tableau original','image':'Figure originale'}.get(card['type'],'Source originale'))
                if card['status']=='partial':st.warning('Extraction partielle : certaines cellules ou informations peuvent manquer. Aucun blanc n’est complété automatiquement.')
                if card.get('image'):st.image(card['image'],caption=f"Source originale · page {card['page']}",width="stretch")
                if card.get('verified_quotes'):
                    with st.expander('Extraits cités et vérifiés',expanded=False):
                        for quotation in card['verified_quotes']:text(quotation)
                if card.get('excerpt'):
                    with st.expander('Extrait original',expanded=card['type']=='text'):text(card['excerpt'])
                if card.get('claims'):
                    st.caption('Affirmations rattachées par le modèle')
                    for claim in card['claims']:text('• '+claim)


def render_answer(service,message):
    result=message['result'];response=result['response'];diag=result.get('diagnostics',{})
    status={'answered':'Réponse avec sources','needs_clarification':'Précision nécessaire','insufficient_evidence':'Preuves insuffisantes'}[response['status']]
    st.caption(status+' · '+message['mode'])
    text(response['answer'])
    notice=result.get('ui',{}).get('notice')
    if notice in MESSAGES:st.warning(MESSAGES[notice])
    if response.get('clarification_question'):st.info(plain(response['clarification_question']))
    if response['uncertainties']:
        for value in response['uncertainties']:st.warning(plain(value))
    seconds=result.get('ui',{}).get('seconds',diag.get('total_seconds'))
    if seconds is not None:st.caption(f"Durée réelle du traitement : {seconds:.2f} s")
    render_sources(service,message)
    if message['mode']=='Agentique':
        with st.expander('Recherches effectuées par l’agent',expanded=False):
            selected=diag.get('planner',{}).get('selected_tools',[])
            if selected:text('Outils choisis : '+', '.join(selected))
            else:st.caption('Aucun outil exécuté : précontrôle, clarification ou repli sûr.')
            for row in diag.get('tools',[]):
                text(f"{row['order']}. {row['tool']} · {row.get('outcome','')} · {row.get('wall_seconds',0):.2f} s")
                if row.get('result_count') is not None:st.caption(f"{row['result_count']} résultats récupérés")
    with st.expander('Détails techniques',expanded=False):
        text('Statut backend : '+response['status'])
        ids=diag.get('retrieved_evidence_ids',[])
        st.caption(f"{len(ids)} éléments récupérés · {len(response['citations'])} citations")
        if ids:st.code('\n'.join(ids),language=None)
        gen=diag.get('generation',{})
        text('Validation structurelle : '+gen.get('citation_validation','non applicable'))
        if diag.get('budget'):st.caption('Budget de traitement coopératif ; pas de garantie d’arrêt instantané du GPU.')
        st.caption('Aucun raisonnement interne ni contenu brut de journal n’est affiché.')


def render_app():
    st.set_page_config(page_title='MAINTiDOC · Assistant documentaire',page_icon='📘',layout='wide',initial_sidebar_state='auto')
    st.html(STYLES)
    initialize_session()
    try:service=get_service()
    except Exception:
        st.title('MAINTiDOC');st.error('Le backend local n’est pas configuré. Vérifiez les prérequis et la configuration du projet.');st.stop()
    health=service.health()
    try:documents=service.catalog() if health['postgresql'] else []
    except UIError:documents=[];health['postgresql']=False
    busy=service.busy()
    with st.sidebar:
        st.subheader('Espace documentaire')
        st.caption('Prototype local · accès de démonstration fixé côté serveur')
        upload=st.file_uploader('Ajouter un PDF',type=['pdf'],max_upload_size=max(1,service.settings.max_pdf_bytes//(1024*1024)),key=f'pdf_upload_{st.session_state.upload_epoch}',help=f"{service.settings.max_pdf_pages} pages au maximum. Le contenu du fichier est vérifié.")
        if st.button('Indexer le document',key='index_document',type='primary',width='stretch',disabled=upload is None or not health['postgresql'] or busy):
            try:
                with st.status('Préparation de l’indexation…',expanded=True) as status:
                    result=service.index_pdf(upload.getvalue(),upload.name,progress=lambda event:status.write(progress_label(event)))
                    status.update(label='Document prêt',state='complete',expanded=False)
                st.session_state.index_result=result
                st.session_state.document_selection=result['document_id']
                st.rerun()
            except UIError as exc:st.error(str(exc))
            except Exception:st.error('L’indexation a été interrompue. Réessayez explicitement ; les caches terminés sont conservés.')
        if st.session_state.index_result:
            indexed=st.session_state.index_result
            if indexed['status']=='already_indexed':st.success('Document déjà indexé · aucun calcul relancé.')
            else:st.success('Indexation terminée.')
            st.caption(f"{indexed['document']['pages']} pages · {indexed['document']['text_vectors']} vecteurs texte · {indexed['document']['visual_vectors']} vecteurs visuels · {indexed['seconds']:.2f} s")
        st.divider()
        ids=[d['document_id'] for d in documents]
        by_id={d['document_id']:d for d in documents}
        if st.session_state.get('document_selection') not in ids:st.session_state.document_selection=ids[0] if ids else None
        selected=st.selectbox('Document actif',options=ids or [None],format_func=lambda value:by_id[value]['title'] if value in by_id else 'Aucun document accessible',key='document_selection',disabled=not ids)
        if selected:
            doc=by_id[selected]
            st.caption(('● Indexé' if doc['status']=='indexed' else '◐ Indexation partielle')+f" · {doc['pages']} pages accessibles")
            if doc['partial_elements']:st.caption(f"{doc['partial_elements']} "+("élément" if doc['partial_elements']==1 else "éléments")+" à extraction partielle")
        st.radio('Mode de recherche',['Agentique','Classique'],index=0,horizontal=True,key='rag_mode',disabled=busy)
        st.caption('L’agent choisit ses recherches.' if st.session_state.rag_mode=='Agentique' else 'Recherche multimodale conventionnelle.')
        st.divider()
        st.caption(('●' if health['postgresql'] else '○')+' PostgreSQL · '+('disponible' if health['postgresql'] else 'indisponible'))
        st.caption(('●' if health['ollama'] else '○')+' Ollama · '+('disponible' if health['ollama'] else 'indisponible'))
        with st.expander('Modèles locaux'):
            for name,value in service.model_information().items():
                st.caption({'qwen':'Réponses','bge':'Texte','clip_image':'Images','clip_text':'Français vers images'}[name]);text(value)
        if st.button('Nouvelle conversation',key='reset_conversation',width='stretch',disabled=busy):
            reset_session();st.rerun()
    left,right=st.columns([7,2],vertical_alignment='center')
    with left:
        st.title('MAINTiDOC',anchor=False)
        st.markdown('Assistant documentaire multimodal et agentique pour la maintenance.')
        if selected:st.caption('Document actif · '+plain(by_id[selected]['title']))
    with right:st.caption('LOCAL · MONO-UTILISATEUR')
    st.info('MAINTiDOC est un assistant documentaire. Il ne contrôle aucun équipement et ne remplace pas un technicien habilité.')
    if not health['postgresql']:st.error('PostgreSQL est indisponible. Démarrez la base locale puis actualisez la page.')
    elif not health['ollama']:st.warning('Ollama est indisponible. Les documents restent consultables ; démarrez le service local avant de poser une question.')
    elif not health['models']:st.warning('Les modèles locaux requis ne correspondent pas à la configuration.')
    if not documents and health['postgresql']:st.info('Ajoutez un PDF et cliquez sur « Indexer le document » pour constituer votre espace documentaire.')
    if not st.session_state.history:
        with st.container(border=True):
            st.subheader('Des réponses à vérifier dans vos sources.')
            st.write('Posez une question précise sur le document actif. Vous pouvez joindre une figure ou un tableau pour éclairer votre demande.')
            st.caption('Les documents, les images et les réponses restent dans cet environnement local.')
    for message in st.session_state.history:
        with st.chat_message('user'):
            text(message['question'])
            if message.get('image_preview'):st.image(message['image_preview'],caption='Image jointe à cette question',width=320)
        with st.chat_message('assistant'):render_answer(service,message)
    pending=st.session_state.pending_request
    if pending and pending['state']=='running':
        st.warning('Une demande précédente est restée sans résultat confirmé. Elle ne sera pas relancée automatiquement.')
        if st.button('Abandonner la demande interrompue',disabled=busy,key='discard_pending'):
            st.session_state.pending_request=None;st.rerun()
    image=None;image_preview=None;image_invalid=False
    with st.expander('Joindre une image à la prochaine question',expanded=False):
        image_upload=st.file_uploader('Image de la question',type=['png','jpg','jpeg','webp'],max_upload_size=max(1,service.settings.max_image_bytes//(1024*1024)),key=f'image_upload_{st.session_state.image_epoch}',disabled=busy)
        if image_upload:
            try:
                image=image_upload.getvalue();image_preview=validate_image_upload(image,service.settings)['preview']
                st.image(image_preview,caption='Aperçu de l’image jointe',width=320)
                st.caption('L’image sera retirée du champ après l’envoi. Elle restera visible dans cet échange.')
            except UIError as exc:st.error(str(exc));image=None;image_invalid=True
    disabled=not documents or not health['postgresql'] or not health['ollama'] or not health['models'] or busy or image_invalid or bool(pending and pending['state']=='running')
    # Entrée en ligne : conserver l'en-tête et l'avis de sécurité visibles au premier affichage mobile.
    with st.container():
        question=st.chat_input('Votre question sur le document actif…',key='question_input',disabled=disabled,max_chars=1200)
    if question is not None:
        try:
            question=validate_question(question)
            request_id=uuid4().hex
            st.session_state.pending_request={'id':request_id,'state':'running'}
            with st.status('Recherche des sources et génération de la réponse…',expanded=False) as status:
                result=service.ask(question,selected,st.session_state.rag_mode,image_data=image,progress=lambda event:status.update(label=progress_label(event)))
                status.update(label='Réponse disponible',state='complete')
            st.session_state.history.append({'id':request_id,'question':question,'mode':st.session_state.rag_mode,'document_id':selected,'image_preview':image_preview,'result':result})
            st.session_state.history=st.session_state.history[-20:]
            st.session_state.pending_request=None
            st.session_state.image_epoch+=1
            st.rerun()
        except UIError as exc:
            st.session_state.pending_request=None;st.error(str(exc))
        except Exception:
            st.session_state.pending_request=None;st.error('La demande a été interrompue. Vous pouvez la reformuler et la renvoyer explicitement.')
    st.caption('Historique limité aux 20 derniers échanges de cette session, affiché mais non transmis au modèle. Les tableaux partiels et les réponses peuvent contenir des approximations ; consultez les sources.')
    st.caption('Projet académique · IA Générative Multimodale · Pr. Mohamed Youssfi')
