import streamlit as st

st.title("✅ Streamlit Form Test")

with st.form("my_form"):
    name = st.text_input("Enter your name")
    age = st.number_input("Enter age", 1, 100)
    submitted = st.form_submit_button("Submit")  # ✅ Button form ke andar hi hai

if submitted:
    st.success(f"Hello {name}, you are {age} years old!")
