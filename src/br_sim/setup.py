from glob import glob
import os

from setuptools import find_packages, setup

package_name = "br_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
         glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"),
         glob("config/*.yaml")),
        (os.path.join("share", package_name, "worlds"),
         glob("worlds/*.sdf")),
        (os.path.join("share", package_name, "models/br_bot"),
         glob("models/br_bot/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="nuwa_br",
    maintainer_email="dev@example.com",
    description="BR decision-layer simulation for Robocon 2027 Nuwa",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "writer = br_sim.writer:main",
            "llc = br_sim.llc:main",
            "decision = br_sim.decision:main",
            "tr_actor = br_sim.tr_actor:main",
            "blue_actor = br_sim.blue_team:main",
        ],
    },
)
