import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
from collections import Counter
from datetime import datetime
from urllib.parse import urlparse, parse_qs

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from supabase import create_client


# ==========================================================
# CREATOR INTELLIGENCE
# YouTube Comment Sentiment & Creator Analytics
# ==========================================================

st.set_page_config(
    page_title="Creator Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

analyzer = SentimentIntensityAnalyzer()


# ------------------------- SUPABASE -------------------------

def get_supabase():
    return create_client(
        st.secrets["SUPABASE_URL"],
        st.secrets["SUPABASE_KEY"]
    )


def get_user_client():
    client = get_supabase()
    session = st.session_state.get("supabase_session")

    if session:
        client.auth.set_session(
            session["access_token"],
            session["refresh_token"]
        )

    return client


# ------------------------- DESIGN -------------------------

st.markdown(
    """
    <style>
    /* CREATOR INTELLIGENCE — MIDNIGHT NAVY / CHAMPAGNE / IVORY */

    :root {
        color-scheme: dark;
        --ci-bg: #0B1220;
        --ci-sidebar: #111C30;
        --ci-card: #17243A;
        --ci-card-soft: #202D44;
        --ci-gold: #E0C581;
        --ci-ivory: #F5F0E6;
        --ci-text: #CBD2DF;
        --ci-muted: #9AA8BC;
        --ci-line: rgba(224, 197, 129, 0.22);
    }

    /* GLOBAL BACKGROUND */

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--ci-bg) !important;
        color: var(--ci-text) !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    [data-testid="stAppViewContainer"] > .main {
        background: var(--ci-bg) !important;
    }

    .main .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, 0.96) !important;
    }

    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        background: transparent !important;
    }

    /* SIDEBAR */

    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background: var(--ci-sidebar) !important;
    }

    section[data-testid="stSidebar"] {
        border-right: 1px solid var(--ci-line) !important;
    }

    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: var(--ci-text) !important;
        -webkit-text-fill-color: var(--ci-text) !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] [data-testid="stHeading"] {
        color: var(--ci-ivory) !important;
        -webkit-text-fill-color: var(--ci-ivory) !important;
        font-family: Georgia, "Times New Roman", serif !important;
    }

    /* BODY TEXT */

    .stApp p,
    .stApp li,
    .stApp label,
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"] {
        color: var(--ci-text);
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    .stApp [data-testid="stCaptionContainer"],
    .stApp .stCaption,
    .muted {
        color: var(--ci-muted) !important;
    }

    /* HEADINGS */

    h1, h2, h3, h4, h5, h6,
    [data-testid="stHeading"] h1,
    [data-testid="stHeading"] h2,
    [data-testid="stHeading"] h3 {
        color: var(--ci-ivory) !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-weight: 600 !important;
        letter-spacing: 0.1px;
    }

    h1 {
        line-height: 1.2 !important;
    }

    /* LINKS */

    a, a:visited {
        color: var(--ci-gold) !important;
    }

    a:hover {
        color: #F2DFAE !important;
    }

    /* AUTHENTICATION TABS */

    [data-testid="stTabs"] [data-baseweb="tab-list"] {
        background: #111C30 !important;
        border: 1px solid var(--ci-line) !important;
        border-radius: 12px !important;
        padding: 5px !important;
        gap: 4px !important;
    }

    [data-testid="stTabs"] button[role="tab"] {
        color: var(--ci-text) !important;
        background: transparent !important;
        border-radius: 8px !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
        font-weight: 600 !important;
    }

    [data-testid="stTabs"] button[role="tab"] p,
    [data-testid="stTabs"] button[role="tab"] div {
        color: inherit !important;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #172033 !important;
        background: var(--ci-gold) !important;
        border-bottom: 0 !important;
    }

    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] div {
        color: #172033 !important;
    }

    [data-testid="stTabs"] [data-baseweb="tab-panel"] {
        background: var(--ci-card) !important;
        color: var(--ci-text) !important;
        border: 1px solid var(--ci-line) !important;
        border-radius: 14px !important;
        padding: 18px !important;
        margin-top: 10px !important;
    }

    /* FORMS */

    [data-testid="stForm"] {
        background: var(--ci-card) !important;
        border: 1px solid var(--ci-line) !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }

    /* INPUT LABELS */

    [data-testid="stTextInput"] label,
    [data-testid="stTextInput"] label p,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stForm"] label,
    [data-testid="stForm"] label p {
        color: var(--ci-ivory) !important;
        -webkit-text-fill-color: var(--ci-ivory) !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    /* TEXT INPUT BACKGROUND AND TEXT */

    [data-testid="stTextInput"],
    [data-testid="stTextInput"] * {
        font-family: "Segoe UI", Arial, sans-serif !important;
    }

    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stTextInput"] [data-baseweb="input"] > div {
        background-color: #101B2D !important;
        border: 1px solid rgba(224, 197, 129, 0.55) !important;
        border-radius: 10px !important;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stTextInput"] input:hover,
    [data-testid="stTextInput"] input:focus,
    [data-testid="stTextInput"] input:active,
    [data-testid="stTextInput"] [data-baseweb="input"] input,
    [data-testid="stTextInput"] [data-baseweb="base-input"] input {
        background-color: #101B2D !important;
        color: var(--ci-ivory) !important;
        -webkit-text-fill-color: var(--ci-ivory) !important;
        caret-color: var(--ci-gold) !important;
        opacity: 1 !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
        font-size: 15px !important;
        font-weight: 400 !important;
    }

    /* PLACEHOLDER */

    [data-testid="stTextInput"] input::placeholder,
    input::placeholder,
    textarea::placeholder {
        color: var(--ci-muted) !important;
        -webkit-text-fill-color: var(--ci-muted) !important;
        opacity: 1 !important;
    }

    /* CHROME / EDGE AUTOFILL */

    [data-testid="stTextInput"] input:-webkit-autofill,
    [data-testid="stTextInput"] input:-webkit-autofill:hover,
    [data-testid="stTextInput"] input:-webkit-autofill:focus,
    [data-testid="stTextInput"] input:-webkit-autofill:active {
        -webkit-text-fill-color: var(--ci-ivory) !important;
        -webkit-box-shadow: 0 0 0 1000px #101B2D inset !important;
        box-shadow: 0 0 0 1000px #101B2D inset !important;
        caret-color: var(--ci-gold) !important;
    }

    /* PASSWORD VISIBILITY BUTTON — CSS EYE ICON */

    [data-testid="stTextInput"] button {
        position: relative !important;
        min-width: 38px !important;
        width: 38px !important;
        height: 38px !important;
        background: transparent !important;
        border: none !important;
        color: transparent !important;
        overflow: hidden !important;
        padding: 0 !important;
    }

    /* Hide the broken Material Symbols word */

    [data-testid="stTextInput"] button span,
    [data-testid="stTextInput"] button [data-testid="stIconMaterial"] {
        font-size: 0 !important;
        color: transparent !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* Eye outline */

    [data-testid="stTextInput"] button::before {
        content: "" !important;
        position: absolute !important;
        width: 17px !important;
        height: 12px !important;
        border: 2px solid var(--ci-gold) !important;
        border-radius: 80% 15% !important;
        transform: rotate(45deg) !important;
        left: 9px !important;
        top: 11px !important;
        box-sizing: border-box !important;
    }

    /* Eye pupil */

    [data-testid="stTextInput"] button::after {
        content: "" !important;
        position: absolute !important;
        width: 5px !important;
        height: 5px !important;
        background: var(--ci-gold) !important;
        border-radius: 50% !important;
        left: 15px !important;
        top: 15px !important;
    }

    [data-testid="stTextInput"] button:hover {
        background: rgba(224, 197, 129, 0.10) !important;
        border-radius: 8px !important;
    }

    /* OTHER INPUTS */

    .stTextArea textarea,
    .stNumberInput input,
    .stDateInput input,
    [data-baseweb="input"] input,
    [data-baseweb="textarea"] textarea {
        background: #101B2D !important;
        color: var(--ci-ivory) !important;
        -webkit-text-fill-color: var(--ci-ivory) !important;
        border: 1px solid var(--ci-line) !important;
        border-radius: 10px !important;
        caret-color: var(--ci-gold) !important;
    }

    /* DROPDOWNS */

    [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: #101B2D !important;
        color: var(--ci-ivory) !important;
        border-color: var(--ci-line) !important;
        border-radius: 10px !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {
        background: var(--ci-card-soft) !important;
        color: var(--ci-ivory) !important;
    }

    [data-baseweb="tag"] {
        background: #34435B !important;
        color: var(--ci-ivory) !important;
    }

    /* BUTTONS */

    div.stButton > button,
    div.stDownloadButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: var(--ci-gold) !important;
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        border: 1px solid var(--ci-gold) !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        min-height: 42px;
        transition: background 0.2s ease, transform 0.2s ease;
    }

    [data-testid="stFormSubmitButton"] button {
        color: #172033 !important;
        -webkit-text-fill-color: #172033 !important;
        font-family: "Segoe UI", Arial, sans-serif !important;
        font-weight: 700 !important;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: #F0DDAA !important;
        color: #111C30 !important;
        border-color: #F0DDAA !important;
        transform: translateY(-1px);
    }

    div.stButton > button:focus,
    div.stDownloadButton > button:focus {
        box-shadow: 0 0 0 2px var(--ci-bg),
                    0 0 0 4px var(--ci-gold) !important;
    }

    /* RADIO BUTTONS AND CHECKBOXES */

    [data-testid="stRadio"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stSelectSlider"] label {
        color: var(--ci-text) !important;
    }

    [data-testid="stSlider"] [role="slider"] {
        background: var(--ci-gold) !important;
    }

    /* MAIN HEADER AND CARDS */

    [data-testid="stVerticalBlockBorderWrapper"] {
        border-color: var(--ci-line) !important;
        background: var(--ci-card) !important;
        border-radius: 16px !important;
    }

    .hero {
        padding: 30px;
        border: 1px solid var(--ci-line);
        border-radius: 20px;
        background: linear-gradient(135deg, #202D44, #121E32);
        box-shadow: 0 14px 40px rgba(0, 0, 0, 0.22);
        margin: 4px 0 24px;
    }

    .hero-title {
        color: var(--ci-ivory) !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-size: clamp(28px, 4vw, 43px);
        line-height: 1.15;
        font-weight: 600;
    }

    .hero-sub {
        color: var(--ci-text) !important;
        font-size: 14px;
        line-height: 1.7;
        margin-top: 12px;
        max-width: 760px;
    }

    .eyebrow, .kicker {
        color: var(--ci-gold) !important;
        text-transform: uppercase;
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    /* METRIC CARDS */

    .metric {
        background: linear-gradient(145deg, #202D44, #17243A);
        border: 1px solid var(--ci-line);
        border-radius: 16px;
        padding: 18px;
        min-height: 108px;
    }

    .metric-label {
        color: var(--ci-muted) !important;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.7px;
        text-transform: uppercase;
    }

    .metric-value {
        color: var(--ci-ivory) !important;
        font-family: Georgia, "Times New Roman", serif !important;
        font-size: 29px;
        font-weight: 700;
        margin-top: 8px;
    }

    .metric-note {
        color: var(--ci-gold) !important;
        font-size: 11px;
        margin-top: 2px;
    }

    /* PANELS AND COMMENT CARDS */

    .panel, .comment-card {
        background: var(--ci-card) !important;
        border: 1px solid var(--ci-line);
        border-radius: 15px;
        padding: 16px 18px;
        margin: 9px 0;
        color: var(--ci-text) !important;
    }

    /* DATAFRAMES AND TABLES */

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        border: 1px solid var(--ci-line) !important;
        border-radius: 12px !important;
        overflow: hidden;
    }

    [data-testid="stDataFrame"] * {
        color: var(--ci-text) !important;
    }

    /* DIVIDERS */

    hr, [data-testid="stDivider"] {
        border-color: var(--ci-line) !important;
    }

    /* ALERTS */

    [data-testid="stAlert"] {
        background: var(--ci-card) !important;
        border: 1px solid var(--ci-line) !important;
        color: var(--ci-text) !important;
    }

    /* EXPANDERS */

    [data-testid="stExpander"] {
        background: var(--ci-card) !important;
        border: 1px solid var(--ci-line) !important;
        border-radius: 12px !important;
    }

    /* IMAGES */

    [data-testid="stImage"] img {
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------- SUPABASE DATA -------------------------

def valid_email(email):
    return bool(
        re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email.strip()
        )
    )


def validate_password(password):

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    if not re.search(r"[A-Z]", password):
        return False, "Password must contain at least one uppercase letter."

    if not re.search(r"[a-z]", password):
        return False, "Password must contain at least one lowercase letter."

    if not re.search(r"[0-9]", password):
        return False, "Password must contain at least one number."

    if not re.search(r"[^A-Za-z0-9]", password):
        return False, "Password must contain at least one special character."

    return True, "Password meets all requirements."


def save_analysis(user_id, info, comments):

    client = get_user_client()

    client.table("analyses").insert({
        "user_id": user_id,
        "video_id": info["video_id"],
        "video_title": info["title"],
        "channel_title": info["channel"],
        "total_comments": len(comments),
        "positive_count": sum(
            1 for c in comments
            if c.get("sentiment") == "Positive"
        ),
        "neutral_count": sum(
            1 for c in comments
            if c.get("sentiment") == "Neutral"
        ),
        "negative_count": sum(
            1 for c in comments
            if c.get("sentiment") == "Negative"
        ),
        "analysis_data": {
            "video_info": info,
            "comments": comments
        },
    }).execute()


def get_history(user_id):

    client = get_user_client()

    response = client.table("analyses").select(
        "id,video_id,video_title,channel_title,created_at"
    ).eq(
        "user_id", user_id
    ).order(
        "created_at", desc=True
    ).execute()

    return [
        (
            r["id"],
            r["video_id"],
            r.get("video_title"),
            r.get("channel_title"),
            "",
            "",
            r.get("created_at", "")
        )
        for r in response.data
    ]


def load_analysis(user_id, analysis_id):

    client = get_user_client()

    response = client.table("analyses").select(
        "analysis_data"
    ).eq(
        "id", analysis_id
    ).eq(
        "user_id", user_id
    ).maybe_single().execute()

    if not response.data:
        return None

    payload = response.data["analysis_data"] or {}

    return (
        payload.get("video_info"),
        payload.get("comments", [])
    )


# ------------------------- AUTHENTICATION -------------------------

def clear_pending_signup():

    for key in (
        "pending_signup_email",
        "pending_signup_password"
    ):
        st.session_state.pop(key, None)


def auth_screen():

    # Use native Streamlit elements for the login heading.
    # This avoids displaying raw HTML if HTML rendering is disabled.
    with st.container(border=True):
        st.caption("CREATOR INTELLIGENCE · PRIVATE WORKSPACE")
        st.title("Your audience. Your insights.")
        st.write(
            "Sign in to analyze public YouTube comments, understand "
            "audience sentiment and organize creator feedback."
        )

    left, right = st.columns([1.05, 1], gap="large")

    with left:

        st.markdown("### Welcome to Creator Intelligence")

        st.markdown(
            """
            - **Understand sentiment** across public YouTube comments
            - **Prioritize feedback** that may need attention
            - **Discover discussion themes**
            - **Keep your analysis history private**
            """
        )

        st.caption(
            "Email verification is required for new accounts."
        )

    with right:

        tab_login, tab_register, tab_verify = st.tabs(
            ["Sign in", "Create account", "Verify email"]
        )

        # ---------------- LOGIN ----------------

        with tab_login:

            with st.form("login_form"):

                email = st.text_input(
                    "Email address",
                    key="login_email"
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    key="login_password"
                )

                submitted = st.form_submit_button(
                    "Sign in",
                    use_container_width=True
                )

            if submitted:

                try:

                    response = get_supabase().auth.sign_in_with_password(
                        {
                            "email": email.strip().lower(),
                            "password": password
                        }
                    )

                    if response.session and response.user:

                        st.session_state.supabase_session = {
                            "access_token": response.session.access_token,
                            "refresh_token": response.session.refresh_token
                        }

                        st.session_state.user = {
                            "id": response.user.id,
                            "email": response.user.email
                        }

                        st.rerun()

                    st.error(
                        "Sign-in failed. Check your email and password."
                    )

                except Exception:

                    st.error(
                        "Sign-in failed. Check your email and password, then try again."
                    )

        # ---------------- REGISTER ----------------

        with tab_register:

            with st.form("register_form"):

                email = st.text_input(
                    "Email address",
                    key="new_email"
                )

                password = st.text_input(
                    "Create password",
                    type="password",
                    key="new_password"
                )

                confirm = st.text_input(
                    "Confirm password",
                    type="password",
                    key="confirm_password"
                )

                st.caption(
                    "Minimum 8 characters, uppercase, lowercase, "
                    "number and special character."
                )

                submitted = st.form_submit_button(
                    "Create account and send OTP",
                    use_container_width=True
                )

            if submitted:

                email = email.strip().lower()

                valid, message = validate_password(password)

                if not valid:

                    st.error(message)

                elif not valid_email(email):

                    st.error("Enter a valid email address.")

                elif password != confirm:

                    st.error("Passwords do not match.")

                else:

                    try:

                        response = get_supabase().auth.sign_up(
                            {
                                "email": email,
                                "password": password
                            }
                        )

                        st.session_state.pending_signup_email = email

                        st.success(
                            "Signup started. Check your email for the "
                            "6-digit verification code, then open Verify email."
                        )

                    except Exception:

                        st.error(
                            "Could not create the account. "
                            "If this email is already registered, sign in instead."
                        )

        # ---------------- VERIFY EMAIL ----------------

        with tab_verify:

            with st.form("verify_signup_form"):

                verify_email = st.text_input(
                    "Email address",
                    value=st.session_state.get(
                        "pending_signup_email", ""
                    ),
                    key="verify_email"
                )

                token = st.text_input(
                    "6-digit OTP",
                    max_chars=6,
                    key="verify_token"
                )

                submitted = st.form_submit_button(
                    "Verify email",
                    use_container_width=True
                )

            if submitted:

                if not re.fullmatch(r"\d{6}", token.strip()):

                    st.error(
                        "Enter the 6-digit code from your email."
                    )

                else:

                    try:

                        response = get_supabase().auth.verify_otp(
                            {
                                "email": verify_email.strip().lower(),
                                "token": token.strip(),
                                "type": "signup"
                            }
                        )

                        if response.session and response.user:

                            st.session_state.supabase_session = {
                                "access_token": response.session.access_token,
                                "refresh_token": response.session.refresh_token
                            }

                            st.session_state.user = {
                                "id": response.user.id,
                                "email": response.user.email
                            }

                            clear_pending_signup()

                            st.success(
                                "Email verified. Your account is ready."
                            )

                            st.rerun()

                        st.success(
                            "Email verified. You can now sign in."
                        )

                    except Exception:

                        st.error(
                            "OTP is invalid or expired. Check the code and try again."
                        )

            if st.button(
                "Resend OTP",
                key="resend_signup_otp",
                use_container_width=True
            ):

                resend_email = verify_email.strip().lower()

                if not valid_email(resend_email):

                    st.error("Enter your email address before requesting a new OTP.")

                else:

                    try:

                        get_supabase().auth.resend({
                            "type": "signup",
                            "email": resend_email
                        })

                        st.success("A new verification code has been sent. Check your email.")

                    except Exception:

                        st.error("Could not resend the code. Wait a moment and try again.")

    st.caption(
        "Verification codes are managed by Supabase Auth. "
        "Never share your OTP or passwords."
    )


if "user" not in st.session_state:
    st.session_state.user = None


if not st.session_state.user:

    auth_screen()
    st.stop()


current_user = st.session_state.user


# ------------------------- YOUTUBE -------------------------

def extract_video_id(url):

    try:

        parsed = urlparse(url.strip())

        host = parsed.netloc.lower().replace("www.", "")

        if host in (
            "youtube.com",
            "m.youtube.com",
            "music.youtube.com"
        ):

            if parsed.path == "/watch":

                video_id = parse_qs(
                    parsed.query
                ).get("v", [None])[0]

            elif parsed.path.startswith(
                ("/shorts/", "/embed/", "/live/")
            ):

                video_id = parsed.path.split("/")[2]

            else:

                video_id = None

        elif host == "youtu.be":

            video_id = parsed.path.strip("/").split("/")[0]

        else:

            video_id = None

        return (
            video_id
            if video_id and re.fullmatch(
                r"[A-Za-z0-9_-]{11}",
                video_id
            )
            else None
        )

    except Exception:

        return None


def get_youtube_service():

    try:
        api_key = st.secrets["YOUTUBE_API_KEY"]
    except Exception:
        api_key = ""

    if not api_key:

        raise ValueError(
            "YouTube API key is missing. Configure YOUTUBE_API_KEY "
            "in .streamlit/secrets.toml or Streamlit Cloud Secrets."
        )

    return build(
        "youtube",
        "v3",
        developerKey=api_key,
        cache_discovery=False
    )


def fetch_video_info(youtube, video_id, url):

    response = youtube.videos().list(
        part="snippet",
        id=video_id
    ).execute()

    items = response.get("items", [])

    if not items:

        raise ValueError(
            "Video not found or it is not publicly accessible."
        )

    snippet = items[0]["snippet"]

    thumbnails = snippet.get("thumbnails", {})

    thumb = (
        thumbnails.get("high")
        or thumbnails.get("medium")
        or thumbnails.get("default")
        or {}
    ).get("url")

    return {
        "video_id": video_id,
        "title": snippet.get("title", "Untitled video"),
        "channel": snippet.get("channelTitle", "Unknown channel"),
        "thumbnail": thumb,
        "url": url,
    }


def fetch_comments(youtube, video_id, limit):

    comments = []
    token = None

    while len(comments) < limit:

        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=min(100, limit - len(comments)),
            pageToken=token,
            textFormat="plainText",
            order="relevance",
        ).execute()

        for item in response.get("items", []):

            snippet = item["snippet"]["topLevelComment"]["snippet"]

            comments.append({
                "author": snippet.get(
                    "authorDisplayName",
                    "Unknown"
                ),
                "comment": snippet.get(
                    "textOriginal"
                ) or snippet.get("textDisplay", ""),
                "likes": int(
                    snippet.get("likeCount", 0)
                ),
                "replies": int(
                    item["snippet"].get("totalReplyCount", 0)
                ),
                "published_at": snippet.get(
                    "publishedAt", ""
                ),
            })

            if len(comments) >= limit:
                break

        token = response.get("nextPageToken")

        if not token:
            break

    return comments


# ------------------------- SENTIMENT ANALYSIS -------------------------

def analyze_comments(raw_comments):

    output = []

    for item in raw_comments:

        text = str(item.get("comment", ""))

        score = analyzer.polarity_scores(text)["compound"]

        sentiment = (
            "Positive"
            if score >= 0.05
            else "Negative"
            if score <= -0.05
            else "Neutral"
        )

        priority_score = (
            (3 if sentiment == "Negative" else 0)
            + (2 if "?" in text else 0)
            + (1 if item.get("likes", 0) >= 5 else 0)
            + (1 if item.get("replies", 0) == 0 else 0)
        )

        priority = (
            "High"
            if priority_score >= 4
            else "Medium"
            if priority_score >= 2
            else "Low"
        )

        output.append({
            **item,
            "sentiment": sentiment,
            "sentiment_score": round(score, 3),
            "priority_score": priority_score,
            "priority": priority,
            "reply_status": (
                "Has replies"
                if item.get("replies", 0)
                else "No replies"
            ),
        })

    return output


# ------------------------- WORD ANALYSIS -------------------------

STOPWORDS = {
    "the", "and", "for", "you", "your", "are", "this", "that",
    "with", "was", "but", "have", "has", "had", "not", "from",
    "they", "them", "their", "its", "very", "just", "what",
    "when", "where", "how", "why", "who", "will", "would",
    "could", "should", "can", "about", "there", "here", "all",
    "one", "too", "much", "more", "been", "being", "into",
    "out", "get", "got", "like", "love", "please", "video",
    "youtube", "https", "http", "www", "our", "we", "my",
    "me", "a", "an", "to", "of", "in", "on", "is", "it",
    "as", "at", "be", "by", "or",
}


def frequent_words(df, limit=12):

    words = []

    for text in df["comment"].fillna("").astype(str):

        tokens = re.findall(
            r"[A-Za-z]{3,}",
            text.lower()
        )

        words.extend(
            w for w in tokens
            if w not in STOPWORDS
        )

    return Counter(words).most_common(limit)


# ------------------------- TOPIC DISCOVERY -------------------------

def discover_topics(df):

    texts = [
        str(t).strip()
        for t in df["comment"].fillna("")
        if str(t).strip()
    ]

    if len(texts) < 6:

        return None, "At least six non-empty comments are needed."

    try:

        vectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=1200,
            ngram_range=(1, 2)
        )

        matrix = vectorizer.fit_transform(texts)

        if matrix.shape[1] == 0:

            return None, "There are not enough meaningful words to identify topics."

        count = min(
            4,
            max(2, len(texts) // 10),
            len(texts)
        )

        model = KMeans(
            n_clusters=count,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(matrix)

        terms = vectorizer.get_feature_names_out()

        results = []

        for cluster in range(count):

            top = model.cluster_centers_[cluster].argsort()[::-1][:5]

            results.append({
                "name": f"Theme {cluster + 1}",
                "keywords": ", ".join(
                    terms[i] for i in top
                ),
                "comments": [
                    texts[i]
                    for i, label in enumerate(labels)
                    if label == cluster
                ],
            })

        return results, None

    except ValueError:

        return None, (
            "Topic discovery could not run on this set of comments. "
            "Try a larger or more varied sample."
        )


# ------------------------- REPLY ASSISTANT -------------------------

def make_reply(row):

    sentiment = row.get("sentiment", "Neutral")

    comment = str(
        row.get("comment", "")
    ).lower()

    if "?" in comment:

        return (
            "Thanks for your question and for watching! "
            "We appreciate your interest. We will consider "
            "your feedback and share more details where possible."
        )

    if sentiment == "Negative":

        return (
            "Thank you for sharing your feedback. "
            "We are sorry this did not meet your expectations. "
            "Your comment is valuable and will help us improve."
        )

    if sentiment == "Positive":

        return (
            "Thank you so much for your kind words and support! "
            "We are glad you enjoyed the video."
        )

    return (
        "Thank you for watching and sharing your thoughts. "
        "We appreciate your feedback."
    )


# ------------------------- UI HELPERS -------------------------

def metric(label, value, note):

    st.markdown(
        f'<div class="metric">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-note">{note}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def title(kicker, heading, description):

    st.markdown(
        f'<div class="kicker">{kicker}</div>',
        unsafe_allow_html=True
    )

    st.subheader(heading)
    st.caption(description)


def comment_card(row):

    with st.container(border=True):

        st.markdown(
            f"**{row.get('author', 'Unknown')}**"
        )

        st.write(
            str(row.get("comment", ""))
        )

        st.caption(
            f"{row.get('sentiment', '—')} sentiment  ·  "
            f"{row.get('priority', '—')} priority  ·  "
            f"{int(row.get('likes', 0))} likes  ·  "
            f"{row.get('reply_status', '—')}"
        )


# ------------------------- SIDEBAR -------------------------

with st.sidebar:

    st.caption("CREATOR SUITE")
    st.markdown("## ◈ Intelligence")
    st.caption("Audience insights workspace")

    st.markdown(
        f"Signed in as **{current_user['email']}**"
    )

    if st.button(
        "Log out",
        use_container_width=True
    ):

        for key in (
            "user",
            "video_info",
            "comments",
            "analysis_ready"
        ):
            st.session_state.pop(key, None)

        st.session_state.pop(
            "supabase_session",
            None
        )

        st.session_state.user = None

        st.rerun()

    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Audience Insights",
            "Priority Inbox",
            "Reply Assistant",
            "Topic Discovery",
            "Reports & History"
        ],
    )

    st.divider()

    st.markdown("**ANALYSIS SETTINGS**")

    comment_limit = st.select_slider(
        "Maximum comments",
        options=[100, 200, 300, 400, 500],
        value=300
    )

    st.caption("Applies to the next analysis.")

    st.divider()

    st.caption(
        "Creator Intelligence · YouTube Data API v3"
    )


# ------------------------- HEADER -------------------------

with st.container(border=True):
    st.caption("CREATOR ANALYTICS WORKSPACE")
    st.title("Understand your audience. Make every comment count.")
    st.write(
        "Analyze public YouTube comments, understand audience sentiment, "
        "identify feedback that may need attention and discover recurring "
        "discussion themes."
    )


# ------------------------- ANALYSIS FORM -------------------------

with st.form("video_analysis_form"):

    st.markdown(
        '<div class="kicker">NEW ANALYSIS</div>',
        unsafe_allow_html=True
    )

    video_url = st.text_input(
        "YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=..."
    )

    submitted = st.form_submit_button(
        "Analyze video",
        use_container_width=True
    )


if submitted:

    video_id = extract_video_id(video_url)

    if not video_id:

        st.error(
            "Enter a valid YouTube video, Shorts or youtu.be URL."
        )

    else:

        try:

            with st.spinner(
                "Fetching video details and public comments..."
            ):

                youtube = get_youtube_service()

                info = fetch_video_info(
                    youtube,
                    video_id,
                    video_url.strip()
                )

                raw = fetch_comments(
                    youtube,
                    video_id,
                    comment_limit
                )

                if not raw:

                    st.warning(
                        "No public comments were returned. "
                        "Comments may be disabled or unavailable."
                    )

                else:

                    analyzed = analyze_comments(raw)

                    save_analysis(
                        current_user["id"],
                        info,
                        analyzed
                    )

                    st.session_state.video_info = info
                    st.session_state.comments = analyzed
                    st.session_state.analysis_ready = True

                    st.success(
                        f"Analysis complete — {len(analyzed)} comments processed."
                    )

        except ValueError as e:

            st.error(str(e))

        except HttpError as e:

            details = str(e)

            if "commentsDisabled" in details:

                st.error("Comments are disabled for this video.")

            elif "quotaExceeded" in details:

                st.error(
                    "YouTube API quota exceeded. Try again after the quota resets."
                )

            elif "videoNotFound" in details:

                st.error(
                    "The video could not be found or is not accessible."
                )

            else:

                st.error(
                    "YouTube API request failed. Check the API key, API enablement and quota."
                )

                st.caption(str(e))

        except Exception as e:

            st.error(
                "The analysis could not be completed."
            )

            st.caption(str(e))


# ------------------------- CURRENT ANALYSIS -------------------------

video_info = st.session_state.get("video_info")

comments = st.session_state.get(
    "comments",
    []
)

ready = bool(
    st.session_state.get("analysis_ready")
    and comments
)

df = (
    pd.DataFrame(comments)
    if ready
    else pd.DataFrame()
)


if ready and video_info:

    a, b = st.columns(
        [1, 4],
        vertical_alignment="center"
    )

    with a:

        if video_info.get("thumbnail"):

            st.image(
                video_info["thumbnail"],
                use_container_width=True
            )

    with b:

        st.markdown(
            f"### {video_info['title']}"
        )

        st.caption(
            f"Channel: {video_info['channel']}"
        )

        st.markdown(
            f"[Watch on YouTube]({video_info['url']})"
        )

    st.divider()


if ready:

    total = len(df)

    positive = int(
        (df.sentiment == "Positive").sum()
    )

    neutral = int(
        (df.sentiment == "Neutral").sum()
    )

    negative = int(
        (df.sentiment == "Negative").sum()
    )

    high_priority = int(
        (df.priority == "High").sum()
    )

    positive_pct = (
        round(positive / total * 100)
        if total
        else 0
    )


# ------------------------- OVERVIEW -------------------------

if page == "Overview":

    title(
        "01 / OVERVIEW",
        "Audience snapshot",
        "A concise view of feedback from the selected video."
    )

    if not ready:

        st.info(
            "Paste a public YouTube video URL above and select "
            "**Analyze video** to begin."
        )

        st.markdown(
            """
            <div class="panel">
                <b>One workspace for creator feedback</b><br><br>
                Analyze sentiment, review comments that may need attention,
                discover discussion themes and export a report for further review.
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:

        cols = st.columns(4)

        with cols[0]:
            metric(
                "Comments analyzed",
                total,
                "Public top-level comments"
            )

        with cols[1]:
            metric(
                "Positive feedback",
                f"{positive_pct}%",
                f"{positive} positive comments"
            )

        with cols[2]:
            metric(
                "Negative feedback",
                negative,
                "Review audience concerns"
            )

        with cols[3]:
            metric(
                "High priority",
                high_priority,
                "Rule-based attention score"
            )

        left, right = st.columns([1.2, 1])

        with left:

            st.markdown("### Sentiment distribution")

            chart = pd.DataFrame({
                "Sentiment": [
                    "Positive",
                    "Neutral",
                    "Negative"
                ],
                "Comments": [
                    positive,
                    neutral,
                    negative
                ]
            })

            fig, ax = plt.subplots(
                figsize=(6, 3.5)
            )

            fig.patch.set_facecolor("#111C30")
            ax.set_facecolor("#111C30")

            bars = ax.bar(
                chart.Sentiment,
                chart.Comments,
                color=[
                    "#83B8A8",
                    "#E0C581",
                    "#D58C88"
                ],
                width=.58
            )

            ax.tick_params(
                colors="#CBD2DF"
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.spines["bottom"].set_color("#52627A")
            ax.spines["left"].set_color("#52627A")

            ax.set_ylabel(
                "Comments",
                color="#9AA8BC"
            )

            for bar in bars:

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    str(int(bar.get_height())),
                    ha="center",
                    va="bottom",
                    color="#F5F0E6"
                )

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        with right:

            st.markdown("### Sentiment breakdown")

            for label, count, color in [
                ("Positive", positive, "#83B8A8"),
                ("Neutral", neutral, "#E0C581"),
                ("Negative", negative, "#D58C88")
            ]:

                pct = (
                    count / total * 100
                    if total
                    else 0
                )

                st.markdown(
                    f'<div style="margin:18px 0">'
                    f'<div style="display:flex;justify-content:space-between">'
                    f'<b>{label}</b>'
                    f'<span style="color:#E0C581">{count} · {pct:.1f}%</span>'
                    f'</div>'
                    f'<div style="height:8px;background:#26364b;border-radius:20px;margin-top:7px">'
                    f'<div style="height:8px;width:{pct}%;background:{color};border-radius:20px"></div>'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )

        st.markdown("### Most liked comments")

        for _, row in df.sort_values(
            "likes",
            ascending=False
        ).head(5).iterrows():

            comment_card(row)


# ------------------------- AUDIENCE INSIGHTS -------------------------

elif page == "Audience Insights":

    title(
        "02 / AUDIENCE INSIGHTS",
        "What your audience is telling you",
        "Patterns from the analyzed comments."
    )

    if not ready:

        st.info(
            "Analyze a video first to unlock audience insights."
        )

    else:

        questions = df[
            df.comment.astype(str).str.contains(
                r"\?",
                regex=True,
                na=False
            )
        ]

        unanswered = df[
            df.replies == 0
        ]

        negative_df = df[
            df.sentiment == "Negative"
        ]

        c1, c2, c3 = st.columns(3)

        with c1:
            metric(
                "Questions",
                len(questions),
                "Comments containing a question mark"
            )

        with c2:
            metric(
                "No replies",
                len(unanswered),
                "Comments with zero replies"
            )

        with c3:
            metric(
                "Negative feedback",
                len(negative_df),
                "Potential concerns to review"
            )

        st.markdown("### Frequently discussed words")

        words = frequent_words(df)

        if words:

            words_df = pd.DataFrame(
                words,
                columns=["Word", "Frequency"]
            )

            fig, ax = plt.subplots(
                figsize=(9, 3.5)
            )

            fig.patch.set_facecolor("#111C30")
            ax.set_facecolor("#111C30")

            ax.barh(
                words_df.Word[::-1],
                words_df.Frequency[::-1],
                color="#E0C581"
            )

            ax.tick_params(
                colors="#CBD2DF"
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.spines["bottom"].set_color("#52627A")
            ax.spines["left"].set_color("#52627A")

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

        else:

            st.info(
                "No frequent keywords were identified in this sample."
            )

        st.markdown("### Audience questions")

        if questions.empty:

            st.info(
                "No question-style comments were found."
            )

        else:

            for _, row in questions.head(12).iterrows():

                comment_card(row)

        st.markdown("### Suggested creator actions")

        if len(negative_df):

            st.markdown(
                "- Review repeated concerns and clarify topics that caused confusion."
            )

        if len(questions):

            st.markdown(
                "- Consider answering common questions in a follow-up video or pinned comment."
            )

        if words:

            st.markdown(
                f"- Explore the recurring discussion around **{words[0][0]}** in future content."
            )

        if (
            not len(negative_df)
            and not len(questions)
            and not words
        ):

            st.caption(
                "Continue monitoring audience feedback as more comments become available."
            )


# ------------------------- PRIORITY INBOX -------------------------

elif page == "Priority Inbox":

    title(
        "03 / PRIORITY INBOX",
        "Feedback that may need attention",
        "Transparent rule-based sorting to help review comments."
    )

    if not ready:

        st.info(
            "Analyze a video first to populate the Priority Inbox."
        )

    else:

        f1, f2, f3 = st.columns(3)

        with f1:

            priority_filter = st.selectbox(
                "Priority",
                ["All", "High", "Medium", "Low"]
            )

        with f2:

            sentiment_filter = st.selectbox(
                "Sentiment",
                ["All", "Positive", "Neutral", "Negative"]
            )

        with f3:

            reply_filter = st.selectbox(
                "Reply status",
                ["All", "Has replies", "No replies"]
            )

        search = st.text_input(
            "Search by comment or author",
            placeholder="Enter a keyword..."
        )

        filtered = df.copy()

        if priority_filter != "All":

            filtered = filtered[
                filtered.priority == priority_filter
            ]

        if sentiment_filter != "All":

            filtered = filtered[
                filtered.sentiment == sentiment_filter
            ]

        if reply_filter != "All":

            filtered = filtered[
                filtered.reply_status == reply_filter
            ]

        if search.strip():

            q = search.strip()

            filtered = filtered[
                filtered.comment.astype(str).str.contains(
                    q,
                    case=False,
                    na=False
                )
                |
                filtered.author.astype(str).str.contains(
                    q,
                    case=False,
                    na=False
                )
            ]

        order = {
            "High": 0,
            "Medium": 1,
            "Low": 2
        }

        filtered = filtered.assign(
            _sort=filtered.priority.map(order)
        ).sort_values(
            ["_sort", "likes"],
            ascending=[True, False]
        ).drop(
            columns="_sort"
        )

        st.caption(
            f"Showing {len(filtered)} of {len(df)} comments"
        )

        if filtered.empty:

            st.info(
                "No comments match the selected filters."
            )

        else:

            for _, row in filtered.iterrows():

                comment_card(row)


# ------------------------- REPLY ASSISTANT -------------------------

elif page == "Reply Assistant":

    title(
        "04 / REPLY ASSISTANT",
        "Create thoughtful reply drafts",
        "Generate a starting point, edit it and review before posting manually."
    )

    if not ready:

        st.info(
            "Analyze a video first to use the Reply Assistant."
        )

    else:

        choices = {
            f"{i} · {str(row['author'])[:24]} — {str(row['comment'])[:65]}": i
            for i, row in df.iterrows()
        }

        selected_label = st.selectbox(
            "Choose a comment",
            list(choices.keys())
        )

        selected_index = choices[selected_label]

        selected = df.iloc[
            selected_index
        ].to_dict()

        comment_card(selected)

        key = f"reply_draft_{selected_index}"

        if st.button("Generate reply draft"):

            st.session_state[key] = make_reply(
                selected
            )

        draft = st.text_area(
            "Edit your reply",
            value=st.session_state.get(key, ""),
            height=150,
            placeholder="Generate a draft or write your own reply..."
        )

        if draft.strip():

            st.download_button(
                "Download reply draft",
                draft,
                "creator_reply_draft.txt",
                "text/plain"
            )

            st.caption(
                "Copy the draft and post it manually through YouTube. "
                "This app does not publish replies."
            )


# ------------------------- TOPIC DISCOVERY -------------------------

elif page == "Topic Discovery":

    title(
        "05 / TOPIC DISCOVERY",
        "Discover recurring discussion themes",
        "TF-IDF and K-Means group comments by text similarity."
    )

    if not ready:

        st.info(
            "Analyze a video first to discover discussion themes."
        )

    else:

        topics, error = discover_topics(df)

        if error:

            st.warning(error)

        else:

            st.success(
                f"Identified {len(topics)} broad discussion groups."
            )

            selected_name = st.selectbox(
                "Select a theme",
                [x["name"] for x in topics]
            )

            topic = next(
                x for x in topics
                if x["name"] == selected_name
            )

            st.markdown(
                f'<div class="panel">'
                f'<div class="kicker">KEYWORDS</div>'
                f'<div style="font-size:18px;font-weight:700">{topic["keywords"]}</div>'
                f'<div class="muted" style="margin-top:8px">{len(topic["comments"])} related comments</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown("### Related comments")

            for text in topic["comments"][:20]:

                st.write("• " + text)

            if len(topic["comments"]) > 20:

                st.caption(
                    f"Showing 20 of {len(topic['comments'])} related comments."
                )


# ------------------------- REPORTS & HISTORY -------------------------

elif page == "Reports & History":

    title(
        "06 / REPORTS & HISTORY",
        "Your saved analyses",
        "Export the current results or reload one of your previous analyses."
    )

    if ready:

        st.markdown("### Current report")

        columns = [
            "author",
            "comment",
            "likes",
            "replies",
            "sentiment",
            "sentiment_score",
            "priority",
            "priority_score",
            "reply_status",
            "published_at",
        ]

        export = df[columns].copy()

        st.download_button(
            "Download comments as CSV",
            export.to_csv(
                index=False
            ).encode("utf-8-sig"),
            f"creator_intelligence_{video_info['video_id']}.csv",
            "text/csv",
        )

        summary = pd.DataFrame({
            "Metric": [
                "Total comments",
                "Positive",
                "Neutral",
                "Negative",
                "High priority"
            ],
            "Value": [
                total,
                positive,
                neutral,
                negative,
                high_priority
            ],
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No current analysis is loaded. You can still reload a saved report."
        )

    st.markdown("### Your analysis history")

    history = get_history(
        current_user["id"]
    )

    if not history:

        st.caption(
            "No saved analyses yet. Analyze a video to create your first record."
        )

    else:

        labels = {
            f"#{r[0]} · {r[2] or 'Untitled video'} · {r[6]}": r[0]
            for r in history
        }

        selected = st.selectbox(
            "Choose a saved analysis",
            list(labels.keys())
        )

        if st.button("Load selected analysis"):

            loaded = load_analysis(
                current_user["id"],
                labels[selected]
            )

            if loaded:

                st.session_state.video_info = loaded[0]
                st.session_state.comments = loaded[1]

                st.session_state.analysis_ready = bool(
                    st.session_state.comments
                )

                st.success("Analysis loaded.")

                st.rerun()

        history_df = pd.DataFrame([
            {
                "Video title": r[2],
                "Channel": r[3],
                "Analyzed at": r[6],
                "Video ID": r[1]
            }
            for r in history
        ])

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )


# ------------------------- FOOTER -------------------------

st.divider()

st.markdown("**CREATOR INTELLIGENCE**")
st.caption("Audience insights · Sentiment analysis · Creator workflow")
