import os
import streamlit as st
from streamlit_ketcher import st_ketcher
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Draw
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURARE PAGINĂ ȘI CHEIE API
# ==========================================
st.set_page_config(
    page_title="ChemAI - Rezolvare Chimie Organică",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 ChemAI — Asistent de Chimie Organică")
st.markdown("Rezolvă probleme de liceu, admitere sau facultate folosind **text, poze sau desen molecular**.")

# Sidebar pentru setări
with st.sidebar:
    st.header("⚙️ Configurare")
    api_key = st.text_input(
        "Cheie API Google Gemini",
        type="password",
        value=os.environ.get("GEMINI_API_KEY", ""),
        help="Obține o cheie gratuită din Google AI Studio"
    )
    nivel = st.selectbox(
        "Nivelul explicației:",
        [
            "Liceu / Bacalaureat (pas cu pas, clar)",
            "Admitere Medicină / Farmacie (riguros, stil grilă)",
            "Universitar (mecanisme electronice, stereochimie avansată)"
        ]
    )
    st.divider()
    st.info("💡 **Sfat:** Poți combina input-urile! De exemplu, desenează o moleculă în editor și scrie întrebarea în tab-ul Text.")

# ==========================================
# 2. UNELTE CHIMICE EXACTE (RDKIT TOOLS)
# ==========================================
def analizeaza_molecula_rdkit(smiles: str) -> dict:
    """
    Analizează o structură chimică pornind de la codul SMILES și returnează 
    formula moleculară exactă, masa molară și nesaturarea echivalentă (NE).
    """
    mol = Chem.MolFromSmiles(smiles)
    if not mol:
        return {"eroare": f"Codul SMILES '{smiles}' nu reprezintă o structură chimică validă."}
    
    formula = rdMolDescriptors.CalcMolFormula(mol)
    masa_molara = round(Descriptors.MolWt(mol), 2)
    
    # Calculăm exact numărul de atomi (inclusiv Hidrogenii impliciți)
    mol_cu_H = Chem.AddHs(mol)
    numar_atomi = {}
    for atom in mol_cu_H.GetAtoms():
        simbol = atom.GetSymbol()
        numar_atomi[simbol] = numar_atomi.get(simbol, 0) + 1
        
    C = numar_atomi.get('C', 0)
    H = numar_atomi.get('H', 0)
    N = numar_atomi.get('N', 0)
    X = sum(numar_atomi.get(hal, 0) for hal in ['F', 'Cl', 'Br', 'I'])
    
    # Formula NE: C - (H + X)/2 + N/2 + 1
    ne = C - (H + X) / 2 + N / 2 + 1
    
    return {
        "smiles_canonic": Chem.MolToSmiles(mol),
        "formula_moleculara": formula,
        "masa_molara_g_mol": masa_molara,
        "nesaturare_echivalenta": ne,
        "compozitie_atomica": numar_atomi,
        "numar_inele": rdMolDescriptors.CalcNumRings(mol)
    }

# ==========================================
# 3. INTERFAȚA DE INPUT (TEXT, POZĂ, DESEN)
# ==========================================
tab_text, tab_desen, tab_poza = st.tabs([
    "📝 Textul problemei", 
    "🧬 Desenează Molecula (Ketcher)", 
    "📷 Încarcă Poză"
])

with tab_text:
    text_problema = st.text_area(
        "Scrie enunțul problemei sau întrebarea ta:",
        height=150,
        placeholder="Ex: Se dă substanța desenată alăturat. Calculați masa molară, nesaturarea echivalentă și scrieți ecuația reacției cu bromul în tetraclorură de carbon."
    )

with tab_desen:
    st.markdown("Desenează structura chimică mai jos, apoi apasă pe butonul **Apply** din colțul dreapta-jos al editorului pentru a salva structura:")
    smiles_desenat = st_ketcher(height=400)
    if smiles_desenat:
        st.success(f"Structură capturată (SMILES): `{smiles_desenat}`")
        # Afișăm o previzualizare randată cu RDKit
        mol_preview = Chem.MolFromSmiles(smiles_desenat)
        if mol_preview:
            img_mol = Draw.MolToImage(mol_preview, size=(250, 200))
            st.image(img_mol, caption="Structura validată de RDKit")

with tab_poza:
    fisier_poza = st.file_uploader(
        "Încarcă o fotografie clară cu problema sau reacția (JPG, PNG):", 
        type=["jpg", "jpeg", "png"]
    )
    imagine_pil = None
    if fisier_poza:
        imagine_pil = Image.open(fisier_poza)
        st.image(imagine_pil, caption="Imaginea încărcată", width=400)

# ==========================================
# 4. PROCESAREA ȘI REZOLVAREA CU AI + RDKIT
# ==========================================
st.divider()

if st.button("🚀 Rezolvă Problema", type="primary", use_container_width=True):
    if not api_key:
        st.error("⚠️ Te rog să introduci cheia API Google Gemini în meniul din stânga!")
        st.stop()
        
    if not text_problema and not smiles_desenat and not imagine_pil:
        st.warning("⚠️ Te rog să introduci un text, să desenezi o moleculă sau să încarci o poză.")
        st.stop()

    with st.spinner("Analizez structurile chimice și calculez rezultatele..."):
        try:
            client = genai.Client(api_key=api_key)
            
            # Construim instrucțiunile de sistem
            system_instruction = f"""
            Ești un profesor expert de chimie organică din România. 
            Nivelul cerut de utilizator este: {nivel}.
            
            REGULI STRICTE:
            1. Dacă primești un cod SMILES sau identifici o moleculă în problemă/poză, APELEAZĂ ÎNTOTDEAUNA funcția `analizeaza_molecula_rdkit` pentru a obține formula moleculară, masa molară și nesaturarea echivalentă exactă. Nu calcula aceste valori manual!
            2. Explică rezolvarea pas cu pas, clar, folosind terminologia chimică corectă în limba română (IUPAC și denumiri uzuale).
            3. Formatează reacțiile chimice clar și evidențiază produșii principali și condițiile de reacție.
            """

            # Pregătim conținutul trimis către model
            continut_cerere = []
            
            prompt_utilizator = "Rezolvă următoarea cerință de chimie organică:\n"
            if text_problema:
                prompt_utilizator += f"\nEnunț text: {text_problema}"
            if smiles_desenat:
                prompt_utilizator += f"\nStructură desenată de utilizator în editor (SMILES): {smiles_desenat}"
            if not text_problema and (smiles_desenat or imagine_pil):
                prompt_utilizator += "\nAnalizează complet structura sau problema din imagine/desen, identifică substanțele, calculează datele caracteristice și explică reacțiile relevante."

            continut_cerere.append(prompt_utilizator)
            
            if imagine_pil:
                continut_cerere.append(imagine_pil)

            # Apelăm modelul Gemini cu Tool Calling activat
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=continut_cerere,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    tools=[analizeaza_molecula_rdkit],
                    temperature=0.15
                )
            )

            st.subheader("✅ Rezolvare:")
            st.markdown(response.text)

        except Exception as e:
            st.error(f"A apărut o eroare la procesare: {str(e)}")
