from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import pickle
import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv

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

def get_feature_explanation(feature_name, value):
    """Get human-readable explanation for a feature value."""
    if feature_name in FEATURE_DESCRIPTIONS and value in FEATURE_DESCRIPTIONS[feature_name]:
        return FEATURE_DESCRIPTIONS[feature_name][value]
    return {'risk': 'unknown', 'desc': f'{feature_name}: {value}'}

def generate_explanation_bullets(prediction_class, factors, input_values, model_name):
    """
    Generate dynamic explanation bullets based on top factors.
    - prediction_class: 0 (Low) or 1 (Severe)
    - factors: dict with importance scores {foundation: 0.35, ...}
    - input_values: dict with actual building parameters
    - model_name: 'decision_tree' or 'logistic_regression'
    """
    bullets = []
    
    # Sort factors by importance
    sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
    
    # Generate bullets for top 3 factors
    for factor_name, importance in sorted_factors[:3]:
        value = input_values.get(factor_name)
        if value is not None:
            desc = get_feature_explanation(factor_name, value)
            importance_pct = round(importance * 100)
            bullets.append(f"• {desc['desc']} ({importance_pct}% factor influence)")
    
    return bullets

def generate_recommendations(prediction_class, factors, input_values):
    """
    Generate actionable recommendations based on prediction and input.
    """
    recommendations = []
    
    # Check most problematic areas
    sorted_factors = sorted(factors.items(), key=lambda x: x[1], reverse=True)
    
    for factor_name, importance in sorted_factors[:2]:
        value = input_values.get(factor_name)
        
        if factor_name == 'superstructure':
            if value in ['stone_mud', 'brick_mud', 'adobe_mud', 'bamboo']:
                recommendations.append("⚠ Consider retrofitting superstructure to RC or engineered design")
        elif factor_name == 'foundation_type':
            if value == 'mud_mortar_stone_brick':
                recommendations.append("⚠ Foundation needs reinforcement or rebuilding with RC")
        elif factor_name == 'other_floor_type':
            if value == 'timber_bamboo_mud':
                recommendations.append("⚠ Update floor system to RCC for better safety")
        elif factor_name == 'age_building':
            age = input_values.get('age_building', 0)
            if age > 50:
                recommendations.append(f"⚠ Building is {age}+ years old—structural audit recommended")
    
    if not recommendations:
        recommendations.append("✓ Building design is resilient. Maintain regular inspections.")
    
    return recommendations

def generate_comparative_analysis(raw_score, damage_grade):
    """
    Generate text describing building's position relative to others.
    raw_score: 0-1 normalized risk score
    """
    percentile = round(raw_score * 100)
    
    if percentile < 20:
        return f"This building ranks in the **top 20%** for earthquake resilience—excellent protection."
    elif percentile < 40:
        return f"This building ranks in the **top 40%**—above-average earthquake resilience."
    elif percentile < 60:
        return f"This building is **average**—moderate earthquake resilience, improvements recommended."
    elif percentile < 80:
        return f"This building ranks in the **bottom 40%**—below-average resilience, significant upgrades needed."
    else:
        return f"This building ranks in the **bottom 20%**—critical vulnerabilities require immediate attention."



import pandas as pd

import pandas as pd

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
    input_values = {
        'age_building': age_building,
        'plinth_area_sq_ft': plinth_area_sq_ft,
        'superstructure': superstructure,
        'foundation_type': foundation_type,
        'other_floor_type': other_floor_type,
    }
    
    explanation_bullets = generate_explanation_bullets(prediction_class, factors, input_values, model_used)
    recommendations = generate_recommendations(prediction_class, factors, input_values)
    comparative_analysis = generate_comparative_analysis(severe_prob, damage_grade)

    return {
        'risk_level': risk_level,
        'damage_grade': damage_grade,
        'confidence': round(max(confidence) * 100) / 100, 
        'factors': factors,
        'model_used': model_used,
        'explanation_bullets': explanation_bullets,
        'recommendations': recommendations,
        'comparative_analysis': comparative_analysis,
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

            # Otherwise, render HTML with result
            return render_template('predict.html', prediction_text=result.get('risk_level', 'Error'))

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