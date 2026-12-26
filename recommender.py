import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class ColdStartRecommender:
    def __init__(self, data_dir="data"):
        self.products = pd.read_csv(f"{data_dir}/products.csv")
        self.users = pd.read_csv(f"{data_dir}/users.csv")
        self.interactions = pd.read_csv(f"{data_dir}/interactions.csv")
        self.products["content"] = (self.products["product_name"].fillna("") + " " +
            self.products["category"].fillna("") + " " + self.products["description"].fillna(""))
        matrix = TfidfVectorizer(stop_words="english").fit_transform(self.products["content"])
        self.similarity = cosine_similarity(matrix)
        self.popularity = self.interactions.groupby("product_id").size()
        self.products["popularity"] = self.products["product_id"].map(self.popularity).fillna(0)

    def _format(self, frame):
        cols = ["product_id","product_name","category","price","rating","popularity"]
        return frame[cols].sort_values(["popularity","rating"], ascending=False)

    def recommend_new_user(self, category=None, max_price=None, top_n=5):
        df=self.products.copy()
        if category and category != "All": df=df[df.category == category]
        if max_price is not None: df=df[df.price <= max_price]
        return self._format(df).head(top_n)

    def recommend_similar_products(self, product_id, top_n=5):
        matches=self.products.index[self.products.product_id == product_id].tolist()
        if not matches: raise ValueError(f"Unknown product_id: {product_id}")
        idx=matches[0]
        scores=sorted(enumerate(self.similarity[idx]),key=lambda x:x[1],reverse=True)
        indices=[i for i,score in scores if i != idx][:top_n]
        result=self.products.iloc[indices][["product_id","product_name","category","price","rating"]].copy()
        result["similarity_score"]=[round(float(score),3) for i,score in scores if i != idx][:top_n]
        return result

    def recommend_existing_user(self, user_id, top_n=5):
        history=self.interactions[self.interactions.user_id == user_id]
        if history.empty: return self.recommend_new_user(top_n=top_n)
        seen=set(history.product_id)
        liked=history.merge(self.products[["product_id","category"]],on="product_id")
        preferred=liked.category.value_counts().index.tolist()
        candidates=self.products[~self.products.product_id.isin(seen)].copy()
        candidates["affinity"]=candidates.category.map({c:len(preferred)-i for i,c in enumerate(preferred)}).fillna(0)
        candidates["score"]=candidates["affinity"]*2+candidates["popularity"]+candidates["rating"]
        return candidates.sort_values("score",ascending=False)[["product_id","product_name","category","price","rating","popularity"]].head(top_n)
