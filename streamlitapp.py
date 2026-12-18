import streamlit as st
import pickle
import numpy as np
import pandas as pd
import os

# Konfiguracija stranice
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Naslov aplikacije
st.title("🏠 House Price Prediction")
st.markdown("---")

# Sidebar za izbor modela
st.sidebar.header("⚙️ Podešavanja")

# Pronalaženje dostupnih modela
available_models = []
model_files = {
    'Random Forest': 'random_forest_pipeline.pkl',
    'Elastic Net': 'elastic_net_pipeline.pkl',
    'LightGBM': 'lightgbm_pipeline.pkl'
}

for name, file in model_files.items():
    if os.path.exists(file):
        available_models.append(name)

# Dodaj najbolji model ako postoji
best_model_files = [f for f in os.listdir('.') if f.startswith('best_pipeline_') and f.endswith('.pkl')]
if best_model_files:
    available_models.insert(0, f"🏆 Best Model")
    model_files['🏆 Best Model'] = best_model_files[0]

if not available_models:
    st.error("❌ Nijedan model nije pronađen! Prvo pokrenite main pipeline skriptu da kreirate modele.")
    st.stop()

selected_model = st.sidebar.selectbox(
    "Izaberite model:",
    available_models
)

# Učitavanje feature names
@st.cache_data
def load_feature_names():
    try:
        with open('feature_names.pkl', 'rb') as f:
            return pickle.load(f)
    except:
        return ['bedrooms', 'bathrooms', 'sqft_living', 'floors', 'view',
                'condition', 'sqft_above', 'sqft_basement', 'yr_renovated', 
                'street', 'city', 'rooms']

feature_names = load_feature_names()

# Učitavanje label encoders
@st.cache_data
def load_label_encoders():
    try:
        # Ovi Label Encoderi se koriste samo za dobijanje liste opcija
        with open('label_encoders.pkl', 'rb') as f:
            return pickle.load(f)
    except:
        return {}

label_encoders = load_label_encoders()

# Učitavanje izabranog modela
@st.cache_resource
def load_model(model_name):
    try:
        model_file = model_files[model_name]
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        return model, model_file
    except Exception as e:
        st.error(f"Greška pri učitavanju modela: {e}")
        return None, None

model, model_file = load_model(selected_model)

if model:
    st.sidebar.success(f"✅ Model učitan: {model_file}")
    
    with st.sidebar.expander("ℹ️ Info o modelu"):
        st.write(model)
    
    with st.sidebar.expander("📋 Model features"):
        for i, feat in enumerate(feature_names, 1):
            st.write(f"{i}. {feat}")

# Glavni sadržaj
col1, col2 = st.columns([2, 1])

with col1:
    st.header("📊 Unesite karakteristike kuće")
    
    # Inicijalizacija input_values
    input_values = {}
    
    # Input forma u tri reda
    row1_col1, row1_col2, row1_col3 = st.columns(3)
    
    with row1_col1:
        if 'bedrooms' in feature_names:
            input_values['bedrooms'] = st.number_input(
                "🛏️ Broj spavaćih soba",
                min_value=1, max_value=15, value=st.session_state.get('bedrooms', 3), step=1
            )
        
        if 'bathrooms' in feature_names:
            input_values['bathrooms'] = st.number_input(
                "🚿 Broj kupatila",
                min_value=1.0, max_value=10.0, value=st.session_state.get('bathrooms', 2.0), step=0.5
            )
        
        if 'rooms' in feature_names:
            input_values['rooms'] = st.number_input(
                "🚪 Ukupan broj soba",
                min_value=1, max_value=30, value=st.session_state.get('rooms', 7), step=1
            )
    
    with row1_col2:
        if 'sqft_living' in feature_names:
            input_values['sqft_living'] = st.number_input(
                "📐 Kvadratura (sqft) - životni prostor",
                min_value=500, max_value=15000, value=st.session_state.get('sqft_living', 2000), step=100
            )
        
        if 'sqft_above' in feature_names:
            input_values['sqft_above'] = st.number_input(
                "📏 Kvadratura iznad prizemlja (sqft)",
                min_value=0, max_value=10000, value=st.session_state.get('sqft_above', 1500), step=100
            )
        
        if 'sqft_basement' in feature_names:
            input_values['sqft_basement'] = st.number_input(
                "🏚️ Kvadratura podruma (sqft)",
                min_value=0, max_value=5000, value=st.session_state.get('sqft_basement', 500), step=100
            )
    
    with row1_col3:
        if 'floors' in feature_names:
            input_values['floors'] = st.number_input(
                "🏢 Broj spratova",
                min_value=1.0, max_value=5.0, value=st.session_state.get('floors', 1.0), step=0.5
            )
        
        if 'view' in feature_names:
            input_values['view'] = st.slider(
                "👁️ Kvalitet pogleda (0-4)",
                min_value=0, max_value=4, value=st.session_state.get('view', 0), step=1
            )
        
        if 'condition' in feature_names:
            input_values['condition'] = st.slider(
                "⭐ Stanje kuće (1-5)",
                min_value=1, max_value=5, value=st.session_state.get('condition', 3), step=1
            )
    
    # Drugi red - kategoričke i dodatne varijable
    st.markdown("---")
    row2_col1, row2_col2 = st.columns(2)
    
    with row2_col1:
        if 'yr_renovated' in feature_names:
            input_values['yr_renovated'] = st.number_input(
                "🔨 Godina renoviranja (0 = nije renovirano)",
                min_value=0, max_value=2024, value=st.session_state.get('yr_renovated', 0), step=1
            )
    
    with row2_col2:
        # Kategoričke varijable - Skladištimo STRING vrednosti!
        if 'street' in feature_names:
            if 'street' in label_encoders:
                street_options = list(label_encoders['street'].classes_)
                # Koristimo index za default vrednost iz session_state, pa vadimo string
                default_index_street = street_options.index(st.session_state.get('street', street_options[0])) if st.session_state.get('street') in street_options else 0
                
                selected_street = st.selectbox("🛣️ Ulica", street_options, index=default_index_street)
                # SAMO SAČUVAJTE STRING (tekstualnu) vrednost
                input_values['street'] = selected_street
            else:
                # Fallback u slučaju da ne postoje label encoderi, ali zadržavamo string/objekat tip
                input_values['street'] = st.text_input("🛣️ Street (placeholder)", value=st.session_state.get('street', 'unknown'))
        
        if 'city' in feature_names:
            if 'city' in label_encoders:
                city_options = list(label_encoders['city'].classes_)
                # Koristimo index za default vrednost iz session_state, pa vadimo string
                default_index_city = city_options.index(st.session_state.get('city', city_options[0])) if st.session_state.get('city') in city_options else 0
                
                selected_city = st.selectbox("🏙️ Grad", city_options, index=default_index_city)
                # SAMO SAČUVAJTE STRING (tekstualnu) vrednost
                input_values['city'] = selected_city
            else:
                # Fallback u slučaju da ne postoje label encoderi, ali zadržavamo string/objekat tip
                input_values['city'] = st.text_input("🏙️ City (placeholder)", value=st.session_state.get('city', 'unknown'))

    st.markdown("---")
    
    # Dugme za predikciju
    predict_button = st.button("🔮 Predvidi cenu", type="primary", use_container_width=True)

with col2:
    st.header("📈 Rezultat")
    
    if predict_button and model:
        # Kreiranje DataFrame sa tačnim redosledom kolona
        # Koristimo samo one features koje su definisane u feature_names
        input_data = pd.DataFrame([{feat: input_values.get(feat, 0) for feat in feature_names}])
        
        try:
            # Predikcija
            prediction = model.predict(input_data)[0]
            
            # Prikaz rezultata
            st.metric(
                label="Predviđena cena",
                value=f"${prediction:,.2f}",
                delta=None
            )
            
            st.success("✅ Predikcija uspešna!")
            
            # Prikaz unetih podataka (sada već sadrže stringove za street/city)
            with st.expander("📋 Uneti podaci"):
                display_values = input_values.copy()
                
                # Nema potrebe za dekodiranjem, jer su street/city već stringovi iz selectbox-a
                # Stavljamo ih u DataFrame za lepši prikaz
                display_df = pd.DataFrame([display_values]).T
                display_df.columns = ['Vrednost']
                
                # Formatiranje numeričkih vrednosti za bolji prikaz
                for index, row in display_df.iterrows():
                    if index in ['sqft_living', 'sqft_above', 'sqft_basement']:
                        try:
                             display_df.loc[index, 'Vrednost'] = f"{int(row['Vrednost']):,}"
                        except:
                            pass
                
                st.dataframe(display_df, use_container_width=True)
            
            # Opseg cena
            lower_bound = prediction * 0.90
            upper_bound = prediction * 1.10
            
            st.info(f"📊 Procenjeni opseg (±10%): ${lower_bound:,.2f} - ${upper_bound:,.2f}")
            
        except Exception as e:
            # Ispisujemo detaljniju grešku
            st.error(f"❌ Greška pri predikciji: {e}")
            with st.expander("🔍 Debug info"):
                st.write("Proverite da li su svi featuresi u input_data ispravnog tipa (float/int za numeričke, object/string za kategoričke).")
                st.write(f"Expected features: {feature_names}")
                st.write(f"Sent features: {list(input_data.columns)}")
                st.write(f"Input Data Types:\n{input_data.dtypes}")
                st.write(f"Input Data Head:\n{input_data.head()}")
                st.write(f"Original Input Values:\n{input_values}")


# Sekcija sa primerima
st.markdown("---")
st.header("💡 Brzi primeri")

# Funkcija za postavljanje default vrednosti za primere
def set_example_values(values):
    for key, val in values.items():
        if key in feature_names:
            st.session_state[key] = val

example_col1, example_col2, example_col3 = st.columns(3)

# Primer vrednosti (za street/city koristimo STRING vrednosti umesto kodiranih INT vrednosti)
# Pošto ne znamo stvarne nazive iz Vašeg skupa podataka, koristimo prve dostupne opcije.
street_example = list(label_encoders.get('street', {0: 'DefaultStreet'}).classes_)[0]
city_example = list(label_encoders.get('city', {0: 'DefaultCity'}).classes_)[0]

examples = {
    "🏡 Manja kuća": {
        'bedrooms': 2, 'bathrooms': 1.0, 'sqft_living': 1200, 'floors': 1.0,
        'view': 0, 'condition': 3, 'sqft_above': 1200, 'sqft_basement': 0,
        'yr_renovated': 0, 'street': street_example, 'city': city_example, 'rooms': 5
    },
    "🏠 Prosečna kuća": {
        'bedrooms': 3, 'bathrooms': 2.0, 'sqft_living': 2000, 'floors': 1.5,
        'view': 1, 'condition': 3, 'sqft_above': 1500, 'sqft_basement': 500,
        'yr_renovated': 2010, 'street': street_example, 'city': city_example, 'rooms': 7
    },
    "🏰 Luksuzna kuća": {
        'bedrooms': 5, 'bathrooms': 3.5, 'sqft_living': 4000, 'floors': 2.0,
        'view': 4, 'condition': 5, 'sqft_above': 3000, 'sqft_basement': 1000,
        'yr_renovated': 2020, 'street': street_example, 'city': city_example, 'rooms': 12
    }
}

# Postavljanje default vrednosti u Streamlit Session State (ključno za primere)
if 'initialized' not in st.session_state:
    set_example_values(examples["🏠 Prosečna kuća"])
    st.session_state['initialized'] = True


for col, (name, values) in zip([example_col1, example_col2, example_col3], examples.items()):
    with col:
        # Kreiramo novu funkciju za button
        if st.button(name, use_container_width=True):
            set_example_values(values)
            st.rerun()

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray;'>
    <p>📊 House Price Prediction | Powered by Machine Learning 🤖</p>
    </div>
    """,
    unsafe_allow_html=True
)