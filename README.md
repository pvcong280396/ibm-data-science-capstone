# IBM Applied Data Science Capstone: SpaceX Falcon 9 Landing Prediction

Predicts whether the Falcon 9 first stage will land, using launch data from 2010 to 2020.

| File | Content |
| --- | --- |
| `capstone_analysis.py` | Web scraping, EDA charts, SQL queries and four classification models |
| `launch_site_maps.py` | Folium maps of launch sites, outcomes and distances |
| `spacex_dash_app.py` | Plotly Dash dashboard |

## Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn beautifulsoup4 folium dash
```

## Data

Save these files in a `data` folder:

| Save as | Source |
| --- | --- |
| `part2.csv` | [dataset_part_2.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_2.csv) |
| `part3.csv` | [dataset_part_3.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/dataset_part_3.csv) |
| `sql.csv` | [Spacex.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/labs/module_2/data/Spacex.csv) |
| `geo.csv` | [spacex_launch_geo.csv](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBM-DS0321EN-SkillsNetwork/datasets/spacex_launch_geo.csv) |
| `wiki.html` | [Wikipedia snapshot](https://en.wikipedia.org/w/index.php?title=List_of_Falcon_9_and_Falcon_Heavy_launches&oldid=1027686922) |

## Run

```bash
python capstone_analysis.py data output
python launch_site_maps.py data output
python spacex_dash_app.py
```

The dashboard opens at http://127.0.0.1:8050.

## Results

- First stage landing rate: 66.7% of 90 launches
- Test accuracy: 83.3% for Logistic Regression, SVM, Decision Tree and KNN
- Best cross-validation accuracy: Decision Tree, 87.7%
