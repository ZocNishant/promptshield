FOLDERS = {"wainjectbench": "wainjectbench", "vpibench": "vpi", "real_clean": "real_clean"}


def decode(data):
    raise NotImplementedError


class Portion:
    def read(self, entry):
        raise NotImplementedError
