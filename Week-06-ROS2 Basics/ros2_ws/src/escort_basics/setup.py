from glob import glob

from setuptools import find_packages, setup

package_name = "escort_basics"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hafsa Anwar",
    description="Week 6 ROS 2 basics for EscortBot",
    license="MIT",
    entry_points={
        "console_scripts": [
            # ros2 run escort_basics <name>
            "people_counter = escort_basics.people_counter:main",
            "crowd_monitor = escort_basics.crowd_monitor:main",
            "escort_desk = escort_basics.escort_desk:main",
            "escort_client = escort_basics.escort_client:main",
        ],
    },
)
