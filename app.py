from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import pickle
import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv
import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate



load_dotenv() # This loads the variables from .env

password = os.getenv("MYSQL_PASSWORD")
sec_key = os.getenv("SECRET_KEY")


app = Flask(__name__)
app.secret_key = sec_key

# ═══════════════════════════════════════════════════════════════
# DATABASE CONFIGURATION
# ═══════════════════════════════════════════════════════════════
app.config['SQLALCHEMY_DATABASE_URI'] = f'mysql+pymysql://root:{password}@localhost:3306/seismos'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SQLALCHEMY_ENGINE_OPTIONS'] = {
    'pool_pre_ping': True,  # Verify connection before using
    'pool_recycle': 3600,   # Recycle connections every hour
}
db = SQLAlchemy(app)

dt_model = pickle.load(open("F:/MiniProject/decision_tree.pkl", 'rb'))
lr_model = pickle.load(open("F:/MiniProject/logistic_regression.pkl", 'rb'))

print("[DEBUG] Decision Tree Classes:", dt_model.classes_)
print("[DEBUG] Logistic Regression Classes:", lr_model.classes_)

# ═══════════════════════════════════════════════════════════════
# DATABASE MODEL
# ═══════════════════════════════════════════════════════════════

class Prediction(db.Model):
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, nullable=False, default=datetime.now, index=True)
    model_used = db.Column(db.String(50), nullable=False)
    age_building = db.Column(db.Integer, nullable=False)
    plinth_area_sq_ft = db.Column(db.Float, nullable=False)
    superstructure = db.Column(db.String(100), nullable=False)
    foundation_type = db.Column(db.String(100), nullable=False)
    other_floor_type = db.Column(db.String(100), nullable=False)
    risk_level = db.Column(db.String(50), nullable=False, index=True)
    damage_grade = db.Column(db.Integer, nullable=False)
    confidence = db.Column(db.Float, nullable=False)

    def to_dict(self):
        """Convert prediction to dictionary for template rendering"""
        return {
            'id': self.id,
            'timestamp': self.timestamp.strftime('%Y-%m-%d %H:%M'),
            'model': self.model_used,
            'age_building': self.age_building,
            'plinth_area_sq_ft': self.plinth_area_sq_ft,
            'superstructure': self.superstructure,
            'foundation_type': self.foundation_type,
            'other_floor_type': self.other_floor_type,
            'result': self.risk_level,
            'damage_grade': self.damage_grade,
            'confidence': self.confidence,
        }

    def __repr__(self):
        return f'<Prediction {self.id}: {self.risk_level} on {self.timestamp}>'

# ═══════════════════════════════════════════════════════════════
# EXPLANATION GENERATORS
# ═══════════════════════════════════════════════════════════════

FEATURE_DESCRIPTIONS = {
    'superstructure': {
        'rc_engineered': {'risk': 'low', 'desc': 'Engineered RC structure with superior seismic design'},
        'rc_non_engineered': {'risk': 'medium', 'desc': 'RC structure without design engineering'},
        'brick_cement': {'risk': 'medium', 'desc': 'Brick with cement mortar—moderate resistance'},
        'stone_cement': {'risk': 'medium', 'desc': 'Stone with cement mortar—moderate resistance'},
        'timber': {'risk': 'medium-high', 'desc': 'Timber structure—flexible but less reliable'},
        'stone_mud': {'risk': 'high', 'desc': 'Stone with mud mortar—very vulnerable to earthquakes'},
        'brick_mud': {'risk': 'high', 'desc': 'Brick with mud mortar—poor seismic performance'},
        'adobe_mud': {'risk': 'critical', 'desc': 'Adobe/mud construction—extremely fragile'},
        'bamboo': {'risk': 'high', 'desc': 'Bamboo structure—limited structural integrity'},
        'stone': {'risk': 'high', 'desc': 'Stone masonry—low ductility'},
        'other': {'risk': 'unknown', 'desc': 'Superstructure type unknown'},
    },
    'foundation_type': {
        'rc': {'risk': 'low', 'desc': 'RC foundation—excellent earthquake resilience'},
        'cement_stone_brick': {'risk': 'medium', 'desc': 'Cement foundation—good stability'},
        'mud_mortar_stone_brick': {'risk': 'high', 'desc': 'Mud mortar foundation—poor earthquake resistance'},
        'bamboo_timber': {'risk': 'high', 'desc': 'Bamboo/timber foundation—weak base support'},
        'other': {'risk': 'medium', 'desc': 'Foundation type unknown'},
    },
    'other_floor_type': {
        'rcc_rb_rbc': {'risk': 'low', 'desc': 'RCC floor system—strong load distribution'},
        'not_applicable': {'risk': 'low', 'desc': 'Single-story or ground floor—minimal risk'},
        'timber_planck': {'risk': 'medium', 'desc': 'Timber plank floors—moderate flexibility'},
        'timber_bamboo_mud': {'risk': 'high', 'desc': 'Traditional timber/mud floors—poor performance'},
    },
}

BASELINE_VALUES = {
    'age_building': 30,
    'plinth_area_sq_ft': 800,
}




import pandas as pd
#1. Setup (Run this once when your server starts)
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = Chroma(persist_directory="./my_local_database", embedding_function=embeddings)

# We use the fast '8b' model to avoid server traffic jams!
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.2) 

def generate_consultation_report(building_inputs, damage_grade, risk_level):
    """
    Takes the ML prediction and generates a full engineering report using local PDFs.
    """
    print("🔍 Searching building codes for relevant retrofitting advice...")
    
    # 1. Create a smart search query based on the specific house!
    superstructure = building_inputs['superstructure']
    search_query = f"How to retrofit and strengthen a {superstructure} building to prevent earthquake damage?"
    
    # Grab the top 4 most relevant paragraphs from your PDFs
    retriever = vector_db.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.invoke(search_query)
    context_text = "\n\n".join(doc.page_content for doc in relevant_docs)

    print("🧠 Drafting the expert report...")
    
    # 2. THE MEGA-PROMPT 📝
    # This dictates EXACTLY how the AI should format the output.
    template = """
    You are an expert structural engineering consultant in Maharashtra, India.
    Your job is to provide a highly detailed, professional consulting report for a homeowner.
    
    Use the provided 'Building Details' and 'ML Risk Assessment' to understand the situation. 
    Use the 'Official Guidelines Context' to provide accurate, localized retrofitting advice.
    If the context does not contain specific advice, rely on general structural engineering best practices, but state that it is general advice.

    IMPORTANT: You are writing this report on behalf of Aditya Khandre, Lead AI Structural Consultant. 
    Always put this name in the "Prepared By" or "From" section at the top of the report.
    The date is the current date when the report is generated.
    =========================================
    BUILDING DETAILS:
    - Superstructure: {superstructure}
    - Foundation: {foundation}
    - Age: {age} years
    - Plinth Area: {area} sq ft

    ML RISK ASSESSMENT:
    - Predicted Damage Grade: {damage_grade} (Scale of 1-5)
    - Overall Risk Level: {risk_level}
    =========================================

    OFFICIAL GUIDELINES CONTEXT (From Local PDFs):
    {context}
    =========================================

    REQUIREMENTS FOR YOUR RESPONSE:
    Write a thorough, easy-to-read report using Markdown formatting. Include the following sections:
    1. **Structural Analysis:** Briefly explain why these specific materials combined with the building's age resulted in this Damage Grade.
    2. **Immediate Safety Actions:** What should the occupants do right now?
    3. **Official Retrofitting Recommendations:** Step-by-step instructions on how to reinforce this specific structure, citing the provided context where possible.
    """
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # 3. Create the simple chain and run it
    chain = prompt | llm
    
    response = chain.invoke({
        "superstructure": building_inputs['superstructure'],
        "foundation": building_inputs['foundation_type'],
        "age": building_inputs['age_building'],
        "area": building_inputs['plinth_area_sq_ft'],
        "damage_grade": damage_grade,
        "risk_level": risk_level,
        "context": context_text
    })
    
    return response.content

def make_prediction(model_choice, age_building, plinth_area_sq_ft,
                    superstructure, foundation_type, other_floor_type):
    """
    Make prediction and return JSON with explanations.
    """
    print(f"--- DEBUGGING INCOMING DATA ---")
    print(f"Superstructure: '{superstructure}' (Type: {type(superstructure)})")
    print(f"Age: '{age_building}' (Type: {type(age_building)})")
    print(f"-------------------------------")
    # ═══════════════════════════════════════════════════════════════
    # 1. CREATE DATAFRAME EXACTLY LIKE TRAINING DATA 'X' 📊
    # ═══════════════════════════════════════════════════════════════
    input_data = pd.DataFrame({
        'superstructure':    [superstructure], 
        'foundation_type':   [foundation_type],   
        'age_building':      [float(age_building)],
        'other_floor_type':  [other_floor_type],   
        'plinth_area_sq_ft': [float(plinth_area_sq_ft)] 
    })

    # ═══════════════════════════════════════════════════════════════
    # 2. THE PIPELINE PREDICTION 🤖
    # ═══════════════════════════════════════════════════════════════
    if model_choice == 'decision_tree':
        prediction_class = dt_model.predict(input_data)[0]
        confidence = dt_model.predict_proba(input_data)[0]
        model_used = 'decision_tree'
    elif model_choice == 'logistic_regression':
        prediction_class = lr_model.predict(input_data)[0]
        confidence = lr_model.predict_proba(input_data)[0]
        model_used = 'logistic_regression'
    else:
        raise ValueError('Unknown model selected')

    # Get probability of class 1 (Severe damage)
    raw_severe_prob = confidence[1] 
    
    # Diagnostics 🛠️
    print(f"\n--- MODEL DIAGNOSTICS ---")
    print(f"Model Used: {model_choice}")
    print(f"Raw Input: {input_data.to_dict('records')}")
    print(f"Raw Prediction Class: {prediction_class}")
    print(f"Raw Probabilities: Class 0 (Safe)={confidence[0]:.4f}, Class 1 (Severe)={confidence[1]:.4f}")
    print(f"-------------------------\n")

    # ═══════════════════════════════════════════════════════════════
    # 3. STRETCH PROBABILITY TO FIT THE 5-LEVEL SCALE 📏
    # ═══════════════════════════════════════════════════════════════
    if model_choice == 'logistic_regression':
        # Stretch LR because its outputs are usually squashed
        min_expected = 0.35
        max_expected = 0.65
        severe_prob = (raw_severe_prob - min_expected) / (max_expected - min_expected)
        severe_prob = max(0.0, min(1.0, severe_prob))
        
    elif model_choice == 'decision_tree':
        # Trees already output wide probabilities based on leaf purity!
        severe_prob = raw_severe_prob

    # Original mapping logic
    if severe_prob < 0.2:
        damage_grade = 1
        risk_level = "Low"
    elif severe_prob < 0.4:
        damage_grade = 2
        risk_level = "Low"
    elif severe_prob < 0.6:
        damage_grade = 3
        risk_level = "Medium"
    elif severe_prob < 0.8:
        damage_grade = 4
        risk_level = "High"
    else:
        damage_grade = 5
        risk_level = "Critical"

    # Feature Importance (Placeholder or dynamic)
    factors = {
        'foundation': 0.35,
        'superstructure': 0.28,
        'age': 0.17,
        'floor_type': 0.12,
        'plinth_area': 0.08
    }

    # ═══════════════════════════════════════════════════════════════

    # 4. GENERATE LLM EXPLANATIONS 💬
    # ═══════════════════════════════════════════════════════════════
    inputs = {
        'superstructure': superstructure,
        'foundation_type': foundation_type,
        'age_building': age_building,
        'plinth_area_sq_ft': plinth_area_sq_ft
    }

  # The ML did its math...
# Now tell the AI to write the report!
    # ai_report_markdown = generate_consultation_report(
    #     building_inputs=inputs, 
    #     damage_grade=damage_grade, 
    #     risk_level=risk_level
    # )

# Add the report to the JSON you send back to the frontend
    return {
        'risk_level': risk_level,
        'damage_grade': damage_grade,
        'confidence': round(max(confidence) * 100) / 100, 
        'factors': factors,
        'model_used': model_used
        # 'expert_report': ai_report_markdown # <-- New!
    }
    
# ═══════════════════════════════════════════════════════════════
# FLASK ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Handle both JSON and form data
            if request.is_json:
                data = request.get_json()
            else:
                data = request.form

            age_building = float(data.get('age_building'))
            plinth_area_sq_ft = float(data.get('plinth_area_sq_ft'))
            superstructure = data.get('superstructure')
            foundation_type = data.get('foundation_type')
            other_floor_type = data.get('other_floor_type')
            model_choice = data.get('model', 'decision_tree')

            # Get prediction with explanations
            result = make_prediction(
                model_choice,
                age_building,
                plinth_area_sq_ft,
                superstructure,
                foundation_type,
                other_floor_type
            )

            # Save to database (before returning)
            prediction = Prediction(
                model_used=model_choice.replace('_', ' ').title(),
                age_building=int(age_building),
                plinth_area_sq_ft=plinth_area_sq_ft,
                superstructure=superstructure,
                foundation_type=foundation_type,
                other_floor_type=other_floor_type,
                risk_level=result.get('risk_level', 'Error'),
                damage_grade=result.get('damage_grade', 0),
                confidence=result.get('confidence', 0),
            )
            db.session.add(prediction)
            db.session.commit()

            # If it's a JSON request, return JSON
            if request.is_json:
                return jsonify(result)

            # ═══════════════════════════════════════════════════════════════
            # 🌟 CHANGED: Package the inputs cleanly for the frontend template
            # ═══════════════════════════════════════════════════════════════
            clean_inputs = {
                'superstructure': superstructure,
                'foundation_type': foundation_type,
                'age_building': age_building,
                'plinth_area_sq_ft': plinth_area_sq_ft
            }

            # Otherwise, render HTML with result PLUS the data needed for the AI button
            return render_template(
                'predict.html', 
                prediction_text=result.get('risk_level', 'Error'),
                damage_grade=result.get('damage_grade', 0),
                raw_inputs=clean_inputs,
                confidence=result.get('confidence', 0)
            )
            # ═══════════════════════════════════════════════════════════════

        except (ValueError, KeyError) as e:
            if request.is_json:
                return jsonify({'error': f'Input error: {e}'}), 400
            else:
                return render_template('predict.html', prediction_text=f'Input error: {e}')
        except Exception as e:
            if request.is_json:
                return jsonify({'error': f'Model error: {e}'}), 500
            else:
                return render_template('predict.html', prediction_text=f'Model error: {e}')

    return render_template('predict.html')

# ═══════════════════════════════════════════════════════════════
# 🌟 NEW BACKGROUND ROUTE: THE AI CONSULTANT 🌟
# ═══════════════════════════════════════════════════════════════
@app.route('/api/get_consultant', methods=['POST'])
def get_consultant():
    try:
        # 1. Catch the JSON data sent by the JavaScript frontend
        data = request.get_json()
        
        print("🚀 Background AI Consultant Triggered! Drafting report...")
        
        # 2. Call your LangChain function (Make sure it's imported at the top of app.py!)
        ai_report_markdown = generate_consultation_report(
            building_inputs=data.get('building_inputs'),
            damage_grade=data.get('damage_grade'),
            risk_level=data.get('risk_level')
        )
        
        print("✅ Report finished! Sending back to frontend.")
        
        # 3. Send the finished text back to the browser
        return jsonify({'expert_report': ai_report_markdown})
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/history')
def history():
    # Get filter parameter if provided
    risk_filter = request.args.get('risk_filter', 'all')

    # Query database
    if risk_filter != 'all':
        history_query = Prediction.query.filter_by(risk_level=risk_filter).order_by(Prediction.timestamp.desc()).all()
    else:
        history_query = Prediction.query.order_by(Prediction.timestamp.desc()).all()

    # Convert to dictionary format for template
    history_data = [pred.to_dict() for pred in history_query]

    return render_template('history.html', history=history_data)

@app.route('/history/clear')
def clear_history():
    # Delete all predictions from database
    Prediction.query.delete()
    db.session.commit()
    return redirect(url_for('history'))

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        print("[OK] Database tables created/verified")
    app.run(debug=True)