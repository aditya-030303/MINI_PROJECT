
## Description

The Building Risk Predictor is a web-based application designed to evaluate the seismic vulnerability of residential structures. 
The system utilizes a dual-engine approach: a Machine Learning model provides statistical damage grade predictions, 
while an AI-powered consultant generates localized engineering advice using Retrieval-Augmented Generation (RAG).
By analyzing structural parameters such as building age, foundation type, and superstructure material, 
the platform empowers users to understand structural risks and follow verified building guidelines for retrofitting and safety.

## Features

* Statistical Damage Prediction: Predicts damage grades (1-5) using Decision Tree and Logistic Regression models.
* AI Structural Consultant: Generates professional reports based on structural engineering codes.
* Historical Data Tracking: Stores previous assessments for future reference and urban planning.
* Interactive Dashboard: Visualizes risk factors through dynamic charts.

## Tech Stack

* Backend: Python, Flask
* Machine Learning: Scikit-learn, Pandas
* AI Orchestration: LangChain
* Language Model: Google Gemini (Default) or other compatible LLMs via API
* Embeddings: Hugging Face (Sentence-Transformers)
* Database: MySQL / PostgreSQL
* Frontend: HTML5, CSS3, JavaScript (Chart.js)

## Project Structure

* `app.py`: Main Flask application handling routing and logic.
* `models.py`: Database schema and model definitions.
* `init_db.py`: Script for initializing the database tables.
* `buiild_database.py`: Script for building or migrating the database.
* `static/`: Contains CSS, images, and JavaScript files.
* `templates/`: HTML templates for the web interface.
* `docs/`: Project documentation and reference materials.

## Installation and Setup

### 1. Clone the Repository
git clone https://github.com/aditya-030303/your-repo-name.git
cd your-repo-name


### 2. Install Dependencies
pip install -r requirements.txt


### 3. Environment Configuration

Create a `.env` file in the root directory and add the following credentials:
GOOGLE_API_KEY=your_google_gemini_api_key
DB_PASSWORD=your_database_password
SECRET_KEY=your_flask_secret_key


Note: While this project uses Gemini by default, the LangChain implementation allows for the integration of different LLM providers (e.g., Groq, OpenAI, or local models).

### 4. Database Initialization

Refer to `DATABASE_SETUP.md` for specific database configurations, then run:
python init_db.py


### 5. Run the Application
python app.py


## Acknowledgments

* Engineering guidelines sourced from IS 13935 and localized building codes.
* Dataset provided by NSET (2015 Gorkha Earthquake records).
* Pre-trained embeddings provided by Hugging Face.


