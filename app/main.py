import os
import sys
import streamlit as st


# ============================================================
# PATH CONFIGURATION
# ============================================================

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.pipeline.predicting_pipeline import PredictionPipeline


PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "Models",
    "Mental_Health_Model.pkl"
)


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="MindScore AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return PredictionPipeline(MODEL_PATH)


try:
    predictor = load_model()

except Exception as e:

    st.error("Unable to load the ML model.")

    with st.expander("Technical Error"):
        st.code(str(e))

    st.stop()


# ============================================================
# GLOBAL CSS
# ============================================================

st.markdown(
    """
<style>

    /* ========================================================
       PAGE
    ======================================================== */

    .stApp {
        background:
            radial-gradient(
                circle at 0% 0%,
                rgba(99, 102, 241, 0.15),
                transparent 30%
            ),
            radial-gradient(
                circle at 100% 10%,
                rgba(6, 182, 212, 0.10),
                transparent 28%
            ),
            linear-gradient(
                135deg,
                #060914,
                #0b1120 50%,
                #111827
            );

        color: #f8fafc;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 3rem;
    }

    #MainMenu {
        visibility: hidden;
    }

    header {
        visibility: hidden;
    }

    footer {
        visibility: hidden;
    }


    /* ========================================================
       INPUT LABELS
       ======================================================== */

    label {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
    }


    /* ========================================================
       INPUT BOXES
       ======================================================== */

    .stNumberInput input {
        background-color: #1e293b !important;
        color: white !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #1e293b !important;
        color: white !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
    }


    /* ========================================================
       BUTTON
       ======================================================== */

    .stButton > button {
        width: 100%;
        height: 55px;

        border: none;
        border-radius: 14px;

        background:
            linear-gradient(
                90deg,
                #6366f1,
                #8b5cf6,
                #06b6d4
            );

        color: white;

        font-size: 16px;
        font-weight: 800;

        box-shadow:
            0 10px 30px rgba(99, 102, 241, 0.30);

        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);

        box-shadow:
            0 15px 40px rgba(99, 102, 241, 0.45);

        color: white;
    }


    /* ========================================================
       MOBILE
       ======================================================== */

    @media (max-width: 768px) {

        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

    }

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# HERO
# ============================================================

st.html(
    """
    <div style="
        position: relative;
        overflow: hidden;
        padding: 32px 38px;
        margin-bottom: 32px;
        border-radius: 24px;
        background:
            linear-gradient(
                135deg,
                rgba(30,41,59,0.97),
                rgba(15,23,42,0.98)
            );
        border: 1px solid rgba(148,163,184,0.15);
        box-shadow: 0 20px 60px rgba(0,0,0,0.35);
    ">

        <div style="
            position:absolute;
            width:280px;
            height:280px;
            right:-100px;
            top:-150px;
            border-radius:50%;
            background:rgba(99,102,241,0.20);
            filter:blur(10px);
        "></div>

        <div style="
            position:relative;
            z-index:2;
        ">

            <div style="
                font-size:40px;
                margin-bottom:5px;
            ">
                🧠
            </div>

            <div style="
                font-size:44px;
                font-weight:900;
                letter-spacing:-1.5px;
                background:
                    linear-gradient(
                        90deg,
                        #ffffff,
                        #c7d2fe,
                        #67e8f9
                    );
                -webkit-background-clip:text;
                -webkit-text-fill-color:transparent;
            ">
                MindScore AI
            </div>

            <div style="
                margin-top:10px;
                max-width:760px;
                color:#94a3b8;
                font-size:16px;
                line-height:1.6;
            ">
                Machine Learning powered mental health score
                prediction using academic, lifestyle, digital
                behavior and stress indicators.
            </div>

            <div style="
                display:inline-block;
                margin-top:16px;
                padding:7px 14px;
                border-radius:50px;
                background:rgba(99,102,241,0.13);
                border:1px solid rgba(129,140,248,0.28);
                color:#c7d2fe;
                font-size:12px;
                font-weight:700;
                letter-spacing:0.4px;
            ">
                ✨ AI / ML PROJECT &nbsp;•&nbsp; PREDICTIVE ANALYTICS
            </div>

        </div>

    </div>
    """
)


# ============================================================
# STUDENT PROFILE HEADER
# ============================================================

st.html(
    """
    <div style="
        margin-top:10px;
        margin-bottom:15px;
    ">

        <div style="
            font-size:22px;
            font-weight:800;
            color:#f8fafc;
        ">
            👤 Student Profile
        </div>

        <div style="
            margin-top:4px;
            color:#64748b;
            font-size:13px;
        ">
            Provide basic demographic and academic information.
        </div>

    </div>
    """
)


# ============================================================
# STUDENT PROFILE INPUTS
# ============================================================

col1, col2, col3 = st.columns(3)


with col1:

    age = st.number_input(
        "Age",
        min_value=10,
        max_value=100,
        value=20,
        step=1
    )

    gender = st.selectbox(
        "Gender",
        [
            "Male",
            "Female"
        ]
    )


with col2:

    academic_level = st.selectbox(
        "Academic Level",
        [
            "High School",
            "Undergraduate",
            "Postgraduate"
        ]
    )

    grouped_country = st.selectbox(
        "Country",
        [
            "India",
            "USA",
            "Canada",
            "Australia",
            "UK",
            "Germany",
            "France",
            "Turkey",
            "Mexico",
            "Other"
        ]
    )


with col3:

    platform = st.selectbox(
        "Most Used Platform",
        [
            "Instagram",
            "Facebook",
            "WhatsApp",
            "Twitter",
            "Snapchat",
            "TikTok",
            "YouTube",
            "LinkedIn"
        ]
    )

    purpose = st.selectbox(
        "Purpose of Use",
        [
            "Education",
            "Entertainment",
            "Communication",
            "Work",
            "Other"
        ]
    )


# ============================================================
# LIFESTYLE HEADER
# ============================================================

st.html(
    """
    <div style="
        margin-top:30px;
        margin-bottom:15px;
    ">

        <div style="
            font-size:22px;
            font-weight:800;
            color:#f8fafc;
        ">
            📊 Lifestyle & Digital Behavior
        </div>

        <div style="
            margin-top:4px;
            color:#64748b;
            font-size:13px;
        ">
            These behavioral indicators are used by the
            machine learning model.
        </div>

    </div>
    """
)


# ============================================================
# LIFESTYLE INPUTS
# ============================================================

life1, life2, life3 = st.columns(3)


with life1:

    study_hours = st.number_input(
        "📚 Study Hours",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.5
    )

    usage_hours = st.number_input(
        "📱 Average Daily Usage Hours",
        min_value=0.0,
        max_value=24.0,
        value=4.0,
        step=0.5
    )


with life2:

    daily_unlocks = st.number_input(
        "🔓 Daily Unlocks",
        min_value=0,
        max_value=500,
        value=60,
        step=1
    )

    physical_activity = st.number_input(
        "🏃 Physical Activity Hours",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.5
    )


with life3:

    sleep_hours = st.number_input(
        "😴 Sleep Hours Per Night",
        min_value=0.0,
        max_value=15.0,
        value=7.0,
        step=0.5
    )

    stress_level = st.selectbox(
        "🧘 Stress Level",
        [
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )


# ============================================================
# PREDICTION BUTTON
# ============================================================

st.markdown("<br>", unsafe_allow_html=True)

button_left, button_center, button_right = st.columns(
    [1, 2, 1]
)


with button_center:

    predict_button = st.button(
        "🧠  ANALYZE MENTAL HEALTH",
        use_container_width=True
    )


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    user_data = {

        "Study_Hours": study_hours,

        "Age": age,

        "Avg_Daily_Usage_Hours": usage_hours,

        "Daily_Unlocks": daily_unlocks,

        "Physical_Activity_Hours": physical_activity,

        "Sleep_Hours_Per_Night": sleep_hours,

        "Stress_Level": stress_level,

        "Gender": gender,

        "Academic_Level": academic_level,

        "Most_Used_Platform": platform,

        "Purpose_Of_Use": purpose,

        "Grouped_Countries": grouped_country
    }


    try:

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = predictor.predict(user_data)

        prediction = float(prediction)

        score = max(
            0.0,
            min(10.0, prediction)
        )

        percentage = (score / 10) * 100


        # ----------------------------------------------------
        # SCORE CATEGORY
        # ----------------------------------------------------

        if prediction >= 7:

            emoji = "😊"
            status = "Excellent Mental Health"

            description = (
                "The model predicts a strong overall score "
                "based on the provided academic, lifestyle "
                "and behavioral indicators."
            )

        elif prediction >= 6:

            emoji = "🙂"
            status = "Good Mental Health"

            description = (
                "The model predicts a generally positive "
                "mental health score based on the provided "
                "indicators."
            )

        elif prediction >= 5:

            emoji = "😐"
            status = "Moderate Mental Health"

            description = (
                "The model predicts a moderate score. "
                "Maintaining balanced sleep, physical activity "
                "and stress management may be beneficial."
            )

        else:

            emoji = "⚠️"
            status = "Needs Attention"

            description = (
                "The model predicts a lower score based on "
                "the provided indicators. Lifestyle and "
                "stress-management factors may deserve attention."
            )


        # ====================================================
        # RESULT CARD
        # ====================================================

        st.html(
            f"""
            <div style="
                margin-top:32px;
                padding:36px;
                text-align:center;
                border-radius:24px;
                background:
                    linear-gradient(
                        145deg,
                        rgba(30,41,59,0.97),
                        rgba(15,23,42,0.99)
                    );
                border:1px solid rgba(148,163,184,0.15);
                box-shadow:0 25px 70px rgba(0,0,0,0.38);
            ">

                <div style="
                    color:#64748b;
                    font-size:11px;
                    font-weight:800;
                    letter-spacing:3px;
                ">
                    AI PREDICTED SCORE
                </div>

                <div style="
                    margin:10px 0;
                    font-size:76px;
                    line-height:1;
                    font-weight:900;
                    background:
                        linear-gradient(
                            90deg,
                            #a5b4fc,
                            #67e8f9
                        );
                    -webkit-background-clip:text;
                    -webkit-text-fill-color:transparent;
                ">
                    {prediction:.2f}
                </div>

                <div style="
                    margin-top:10px;
                    font-size:24px;
                    font-weight:800;
                    color:#f8fafc;
                ">
                    {emoji} {status}
                </div>

                <div style="
                    max-width:700px;
                    margin:12px auto 0;
                    color:#94a3b8;
                    font-size:14px;
                    line-height:1.6;
                ">
                    {description}
                </div>

                <div style="
                    max-width:700px;
                    height:13px;
                    margin:25px auto 7px;
                    background:#1e293b;
                    border-radius:50px;
                    overflow:hidden;
                ">

                    <div style="
                        width:{percentage:.1f}%;
                        height:100%;
                        border-radius:50px;
                        background:
                            linear-gradient(
                                90deg,
                                #ef4444,
                                #f59e0b,
                                #22c55e
                            );
                    "></div>

                </div>

                <div style="
                    max-width:700px;
                    margin:auto;
                    display:flex;
                    justify-content:space-between;
                    color:#64748b;
                    font-size:11px;
                ">

                    <span>0 — Low</span>

                    <span>5 — Moderate</span>

                    <span>10 — Excellent</span>

                </div>

            </div>
            """
        )


        # ====================================================
        # INSIGHTS HEADER
        # ====================================================

        st.html(
            """
            <div style="
                margin-top:32px;
                margin-bottom:15px;
            ">

                <div style="
                    font-size:21px;
                    font-weight:800;
                    color:#f8fafc;
                ">
                    🔍 Prediction Insights
                </div>

                <div style="
                    margin-top:4px;
                    color:#64748b;
                    font-size:13px;
                ">
                    The model considers multiple dimensions
                    of student behavior.
                </div>

            </div>
            """
        )


        # ====================================================
        # INSIGHT CARDS
        # ====================================================

        insight1, insight2, insight3 = st.columns(3)


        with insight1:

            st.html(
                """
                <div style="
                    min-height:160px;
                    padding:22px;
                    border-radius:18px;
                    background:rgba(30,41,59,0.55);
                    border:1px solid rgba(148,163,184,0.10);
                ">

                    <div style="
                        font-size:27px;
                        margin-bottom:8px;
                    ">
                        📱
                    </div>

                    <div style="
                        color:#e2e8f0;
                        font-size:16px;
                        font-weight:750;
                        margin-bottom:7px;
                    ">
                        Digital Behavior
                    </div>

                    <div style="
                        color:#94a3b8;
                        font-size:13px;
                        line-height:1.55;
                    ">
                        Daily screen usage, unlock frequency,
                        preferred platform and usage purpose
                        are considered by the model.
                    </div>

                </div>
                """
            )


        with insight2:

            st.html(
                """
                <div style="
                    min-height:160px;
                    padding:22px;
                    border-radius:18px;
                    background:rgba(30,41,59,0.55);
                    border:1px solid rgba(148,163,184,0.10);
                ">

                    <div style="
                        font-size:27px;
                        margin-bottom:8px;
                    ">
                        💤
                    </div>

                    <div style="
                        color:#e2e8f0;
                        font-size:16px;
                        font-weight:750;
                        margin-bottom:7px;
                    ">
                        Lifestyle
                    </div>

                    <div style="
                        color:#94a3b8;
                        font-size:13px;
                        line-height:1.55;
                    ">
                        Sleep duration, study hours and physical
                        activity provide important lifestyle
                        indicators.
                    </div>

                </div>
                """
            )


        with insight3:

            st.html(
                """
                <div style="
                    min-height:160px;
                    padding:22px;
                    border-radius:18px;
                    background:rgba(30,41,59,0.55);
                    border:1px solid rgba(148,163,184,0.10);
                ">

                    <div style="
                        font-size:27px;
                        margin-bottom:8px;
                    ">
                        🧘
                    </div>

                    <div style="
                        color:#e2e8f0;
                        font-size:16px;
                        font-weight:750;
                        margin-bottom:7px;
                    ">
                        Stress & Profile
                    </div>

                    <div style="
                        color:#94a3b8;
                        font-size:13px;
                        line-height:1.55;
                    ">
                        Stress level, age, academic level,
                        gender and country are incorporated
                        into the prediction.
                    </div>

                </div>
                """
            )


        # ====================================================
        # DISCLAIMER
        # ====================================================

        st.html(
            """
            <div style="
                margin-top:28px;
                padding:16px 20px;
                border-radius:14px;
                background:rgba(15,23,42,0.65);
                border:1px solid rgba(148,163,184,0.08);
                color:#64748b;
                text-align:center;
                font-size:12px;
                line-height:1.6;
            ">

                ⚕️ <b>Important:</b>
                This application provides an ML-based estimate
                for educational and research purposes only.
                It is not a medical diagnosis or a substitute
                for professional mental health advice.

            </div>
            """
        )


    except Exception as e:

        st.error(
            "❌ Prediction failed."
        )

        st.warning(
            "Please verify that your input feature names "
            "and categorical values match the training data."
        )

        with st.expander("🔧 Technical Error"):

            st.code(str(e))


# ============================================================
# FOOTER
# ============================================================

st.html(
    """
    <div style="
        margin-top:25px;
        padding-top:20px;
        border-top:1px solid rgba(148,163,184,0.08);
        text-align:center;
        color:#475569;
        font-size:12px;
    ">

        🧠 <b>MindScore AI</b>
        &nbsp;•&nbsp;
        Built with

        <span style="
            color:#94a3b8;
            font-weight:700;
        ">
            Python
            •
            Streamlit
            •
            Machine Learning
            •
            Predictive Analytics
        </span>

    </div>
    """
)