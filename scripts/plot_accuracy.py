"""Create evaluation figures from results produced by evaluate_accuracy.py."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
OUT=RESULTS/"graphs"

def save(fig,name):
    fig.tight_layout(); fig.savefig(OUT/name,dpi=300,bbox_inches="tight"); plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=pd.read_csv(RESULTS/"accuracy_results.csv")
    summary=pd.read_csv(RESULTS/"accuracy_summary.csv")
    successful=results[results.prediction_status=="successful"].copy()
    successful["signed_error_g"]=successful.estimated_weight_g-successful.actual_weight_g
    categories=list(results.food_category.dropna().drop_duplicates())
    colors={"dev":"#4C78A8","test":"#F58518"}

    fig,ax=plt.subplots(figsize=(8,6))
    for split in ["dev","test"]:
        part=successful[successful.split==split]
        if not part.empty: ax.scatter(part.actual_weight_g,part.estimated_weight_g,label=f"{split} (n={len(part)})",alpha=.75,color=colors[split],edgecolors="white",linewidth=.4)
    if not successful.empty:
        lo=min(successful.actual_weight_g.min(),successful.estimated_weight_g.min()); hi=max(successful.actual_weight_g.max(),successful.estimated_weight_g.max())
        ax.plot([lo,hi],[lo,hi],"k--",label="Perfect prediction")
    ax.set_title("Actual vs Estimated Weight"); ax.set_xlabel("Actual weight (g)"); ax.set_ylabel("Estimated weight (g)"); ax.legend(); save(fig,"actual_vs_estimated_weight.png")

    for metric,title,ylabel,filename in [("mae_g","Mean Absolute Error by Food Category","MAE (g)","mae_by_food.png"),("mape_pct","Mean Absolute Percentage Error by Food Category","MAPE (%)","mape_by_food.png")]:
        fig,ax=plt.subplots(figsize=(9,6)); x=np.arange(len(categories)); width=.36
        for j,split in enumerate(["dev","test"]):
            vals=[]; labels=[]
            for food in categories:
                row=summary[(summary.split==split)&(summary.food_category==food)].iloc[0]
                vals.append(row[metric]); labels.append(f"{split} (n={int(row.successful_predictions)})")
            ax.bar(x+(j-.5)*width,vals,width,label=labels[0],color=colors[split])
        ax.set_title(title); ax.set_ylabel(ylabel); ax.set_xticks(x,categories,rotation=20,ha="right"); ax.legend(); save(fig,filename)

    fig,ax=plt.subplots(figsize=(8,6))
    if not successful.empty:
        ax.hist(successful.loc[successful.signed_error_g<0,"signed_error_g"],bins=12,color="#4C78A8",alpha=.8,label="Underestimation")
        ax.hist(successful.loc[successful.signed_error_g>=0,"signed_error_g"],bins=12,color="#E45756",alpha=.8,label="Overestimation")
    ax.axvline(0,color="black",linestyle="--"); ax.set_title(f"Prediction Error Distribution (n={len(successful)})"); ax.set_xlabel("Estimated − actual weight (g)"); ax.set_ylabel("Image count"); ax.legend(); save(fig,"prediction_error_distribution.png")

    fig,ax=plt.subplots(figsize=(10,6)); x=np.arange(len(categories)); bottom=np.zeros(len(categories))
    for status,color,label in [("successful","#59A14F","Successful"),("refused","#F2CF5B","Refused"),("error","#E15759","Error")]:
        vals=[]
        for food in categories:
            group=results[results.food_category==food]; vals.append(100*(group.prediction_status==status).sum()/len(group) if len(group) else 0)
        ax.bar(x,vals,bottom=bottom,label=label,color=color); bottom+=np.array(vals)
    ax.set_title("Prediction Outcome Rate by Food Category"); ax.set_ylabel("Images (%)"); ax.set_ylim(0,100); ax.set_xticks(x,categories,rotation=20,ha="right"); ax.legend(); save(fig,"prediction_outcome_rate_by_food.png")
    print("Created:", ", ".join(str(p.relative_to(ROOT)) for p in sorted(OUT.glob("*.png"))))

if __name__=="__main__": main()
