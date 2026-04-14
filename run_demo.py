from src.parser.chart_parser import VedicChartParser

parser = VedicChartParser()

chart = parser.parse(
    name="Harshit",
    year=1998,
    month=8,
    day=15,
    hour=10,
    minute=30,
    city="Mumbai",
    nation="IN"
)

print("Lagna:", chart.lagna_sign)
for name, planet in chart.planets.items():
    print(name, planet.sign, planet.house, planet.dignity)