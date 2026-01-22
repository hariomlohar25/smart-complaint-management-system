import csv
import random

complaints_data = [
    ("washroom is dirty", "Infrastructure", "Medium"),
    ("ragging issue in hostel", "Harassment", "High"),
    ("teacher not explaining properly", "Academics", "Medium"),
    ("exam result not declared", "Examination", "High"),
    ("fees payment portal not working", "Administration", "High"),
    ("library books are outdated", "Library", "Low"),
    ("hostel food quality is poor", "Hostel", "Medium"),
    ("college bus timing issue", "Transport", "Medium"),
    ("wifi not working in campus", "Infrastructure", "Medium"),
    ("staff behavior is rude", "Administration", "High"),
    ("classroom fans not working", "Infrastructure", "Low"),
    ("attendance issue in subject", "Academics", "Medium"),
    ("marks not updated", "Examination", "High"),
    ("hostel room water problem", "Hostel", "Medium"),
    ("library timing issue", "Library", "Low")
]

rows = []

for _ in range(1000):
    rows.append(random.choice(complaints_data))

with open("complaints.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["complaint", "category", "priority"])
    writer.writerows(rows)

print("✅ complaints.csv generated with 1000 records")
