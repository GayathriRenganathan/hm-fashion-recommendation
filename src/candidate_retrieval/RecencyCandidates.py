import pandas as pd
from typing import List

from src.candidate_retrieval.BaseCandidateGenerator import BaseCandidateGenerator
from ..models.baseline_model import create_recency_baseline  

class RecencyCandidates(BaseCandidateGenerator):
    def __init__(self, transactions: pd.DataFrame, articles: pd.DataFrame, lookback_weeks: int = 12, k: int = 20):
        super().__init__(transactions, articles)
        self.lookback_weeks = lookback_weeks
        self.k = k
        self.recommender_func = None
        
        # Get the recency-based recommender function
        self._update_recommender()


    def _update_recommender(self) -> None:
        # Filter transactions to the lookback window
        history = self.get_recent_history(self.lookback_weeks)

        # Get the recency-based recommender to generate candidates for users.
        if history.empty:
            self.recommender_func = lambda customers, k: pd.DataFrame(columns=["customer_id", "article_id"])
        else:
            self.recommender_func = create_recency_baseline(history)

    def generate(self, users: List[str]) -> pd.DataFrame:
        if len(users) == 0 or self.recommender_func is None:
            return pd.DataFrame(columns=["customer_id", "article_id"])
            
        # Generate recency-based candidates for the given users
        df = self.recommender_func(users, k=self.k)
        # Drop the local rank column 
        if "rank" in df.columns:
            df = df.drop(columns=["rank"])
        
        print("Generated recency candidates")
        return df