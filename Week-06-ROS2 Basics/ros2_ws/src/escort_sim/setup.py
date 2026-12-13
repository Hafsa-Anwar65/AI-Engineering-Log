from glob import glob

from setuptools import find_packages, setup

package_name = "escort_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/urdf", glob("urdf/*")),
        ("share/" + package_name + "/worlds", glob("worlds/*.sdf")),
        ("share/" + package_name + "/maps", glob("maps/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hafsa Anwar",
    description="EscortBot in Gazebo with Nav2",
    license="MIT",
    entry_points={
        "console_scripts": [
            "explore = escort_sim.explore:main",
            "tour = escort_sim.tour:main",
            "plot_tour = escort_sim.plot_tour:main",
            "gate1_check = escort_sim.gate1_check:main",
        ],
    },
)
