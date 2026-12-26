import streamlit as st
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__),"src"))
from recommender import ColdStartRecommender

st.set_page_config(page_title="Cold-Start Product Recommender",page_icon="🛍️",layout="wide")
st.title("🛍️ Cold-Start Product Recommendation System")
st.caption("Recommendations for new users, existing users and newly launched products.")

@st.cache_resource
def load_engine():
    return ColdStartRecommender(data_dir=os.path.join(os.path.dirname(__file__),"data"))
rec=load_engine()
mode=st.sidebar.selectbox("Scenario",["New user (no history)","Existing user","New product (similar items)"])
top_n=st.sidebar.slider("Number of recommendations",3,10,5)

if mode=="New user (no history)":
    st.subheader("First-time customer")
    category=st.selectbox("Preferred category",["All"]+sorted(rec.products.category.unique().tolist()))
    budget=st.number_input("Maximum budget (₹)",min_value=0,value=20000,step=500)
    if st.button("Recommend products",type="primary"):
        st.dataframe(rec.recommend_new_user(category,budget if budget>0 else None,top_n),use_container_width=True,hide_index=True)
elif mode=="Existing user":
    user_id=st.selectbox("Demo user",sorted(rec.users.user_id.unique()))
    if st.button("Recommend products",type="primary"):
        st.dataframe(rec.recommend_existing_user(user_id,top_n),use_container_width=True,hide_index=True)
else:
    product_id=st.selectbox("Choose a product",rec.products.product_id.tolist())
    if st.button("Find similar products",type="primary"):
        st.dataframe(rec.recommend_similar_products(product_id,top_n),use_container_width=True,hide_index=True)

with st.expander("About the project"):
    st.markdown("New users: popularity + preferences. New products: TF-IDF + cosine similarity. Existing users: category-affinity and popularity baseline. Dataset is synthetic and for learning/demo purposes.")
