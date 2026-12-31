"""Everything is in pyproject.toml. This only keeps developer tools out of what people install."""
from setuptools import setup
from setuptools.command.build_py import build_py

SHIPPED_KIT = {"__init__", "mlx_engine", "signals_live", "signals_common", "hop_test"}
NOT_SHIPPED = {("guminode", "testnet"), ("guminet", "demo"), ("gumichain", "harness")}


class Build(build_py):
    def find_package_modules(self, package, package_dir):
        found = super().find_package_modules(package, package_dir)
        return [m for m in found if (package != "kit" or m[1] in SHIPPED_KIT) and (package, m[1]) not in NOT_SHIPPED]


setup(cmdclass={"build_py": Build})
