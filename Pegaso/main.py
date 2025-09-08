from agri_simulator import run_simulation

# Esegui la simulazione per un periodo e un numero di campi definiti
frames = run_simulation(
    start="2024-03-01",
    end="2024-10-31",
    region="Azienda-Demo",
    n_fields=5
)

# Estrai i dataset
env_df = frames["environment"]
prod_df = frames["production"]

# Salva i risultati in CSV
env_df.to_csv("dati_ambientali.csv", index=False)
prod_df.to_csv("dati_produzione.csv", index=False)

print("✅ Simulazione completata! File generati: dati_ambientali.csv, dati_produzione.csv")
