"""Dalla chiamata di un metodo alla chiamata dell'oggetto."""

class Traslazione:
    def __init__(self, delta):
        self.delta = delta

    def applica(self, x):
        return x + self.delta

    def __call__(self, x):
        return self.applica(x)


if __name__ == "__main__":
    trasla = Traslazione(3)
    print(trasla.applica(4))  # 7
    print(trasla(4))          # 7
