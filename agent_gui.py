import streamlit as st
from agent_interactive import evaluate_argument  # OpenAI version

st.title("Argument Strength AI Agent")
st.write("Enter an argument and get its strength evaluation:")

user_input = st.text_area("Enter your argument here:")

if st.button("Evaluate"):
    if user_input.strip() != "":
        result = evaluate_argument(user_input)
        st.subheader("Evaluation Result:")
        st.write(result)
    else:
        st.warning("Please enter an argument to evaluate.")
