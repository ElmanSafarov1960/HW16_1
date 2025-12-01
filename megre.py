parts = [
    "models/vgg_part1",
    "models/vgg_part2",
    "models/vgg_part3",
    "models/vgg_part4",
    "models/vgg_part5",
    "models/vgg_part6",
    "models/vgg_part7",
]

with open("models/vgg16_fashion.keras", "wb") as output:
    for part in parts:
        with open(part, "rb") as f:
            output.write(f.read())

print("Файл успешно восстановлен!")