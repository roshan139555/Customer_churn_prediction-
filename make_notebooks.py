import nbformat as nbf
from nbclient import NotebookClient

setup = "import sys\nsys.path.insert(0, '../src')\nimport pandas as pd\nfrom IPython.display import Image, Markdown, display\nfrom data_preprocessing import *"
show = "def show(*names):\n    for n in names:\n        display(Image(filename=str(VIZ / f'{n}.png'), width=750))"
books = {
    "01_data_cleaning": [
        ("md", "# Data cleaning and preprocessing"),
        "raw = load_raw()\nraw.head()", "inspect(raw)",
        ("md", "`TotalCharges` is blank only for customers with `tenure = 0`, so it is set to 0."),
        "df = clean(raw)\ndf.to_csv(CLEAN_PATH, index=False)\ndf.isna().sum().sum()",
        "X_train, X_test, y_train, y_test = split(df)\nprint(X_train.shape, X_test.shape, y_train.mean(), y_test.mean())",
        ("md", "The preprocessor is fitted on training data only."),
        "pre = build_preprocessor().fit(X_train)\npd.DataFrame(pre.transform(X_train[:5]), columns=pre.get_feature_names_out()).T"],
    "02_sql_analysis": [
        ("md", "# SQL analysis (SQLite)\nQueries are in `sql/analysis_queries.sql`."),
        "from sql_analysis import run, load_queries\nqueries = load_queries()\nfor name, result in run().items():\n    display(Markdown(f'### {name}\\n```sql\\n{queries[name]}\\n```'))\n    display(result)"],
    "03_exploratory_data_analysis": [
        ("md", "# Exploratory data analysis"),
        "from eda import run\nnotes = run()\nfor name, note in notes.items():\n    display(Markdown(f'### {name[3:].replace(\"_\", \" \").title()}\\n{note}'))\n    show(name)",
        ("md", "## Main factors associated with churn\nShort tenure, month-to-month contracts, fiber optic internet, electronic check payment and higher monthly charges. Gender shows almost no difference. These are associations, not proof of cause.")],
    "04_model_training": [
        ("md", "# Model training and tuning\nSelection uses cross-validation on training data only. The grid search takes several minutes."),
        "from train_models import run\ncv_table, test_table, reports = run()\ncv_table.round(4)",
        "test_table.round(4)", "for name, r in reports.items():\n    print(name); print(r)",
        "show('13_confusion_matrices', '14_roc_curves', '15_model_comparison_cv', '16_model_comparison_test')",
        "from hyperparameter_tuning import run as tune\nsummary, comparison, top = tune()\nsummary",
        "comparison.round(4)", "show('17_feature_importance')"],
    "05_customer_segmentation": [
        ("md", "# K-Means customer segmentation\n`Churn` and `customerID` are not clustering inputs."),
        "from customer_segmentation import run\nscores, profile, contract, internet, services = run()\nscores",
        "show('18_elbow_silhouette')", "profile.round(2)",
        "display(contract.round(1), internet.round(1), services.round(1))",
        "show('19_segments_tenure_charges', '20_segments_pca', '21_segment_contracts', '22_segment_services', '23_segment_churn')"],
}
import sys
for name in sys.argv[1:] or books:
    cells = [nbf.v4.new_code_cell(setup + "\n" + show)]
    for c in books[name]:
        cells.append(nbf.v4.new_markdown_cell(c[1]) if isinstance(c, tuple) else nbf.v4.new_code_cell(c))
    nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(nb, timeout=280, resources={"metadata": {"path": "notebooks"}}).execute()
    nbf.write(nb, f"notebooks/{name}.ipynb")
    print("executed", name, flush=True)
