from setuptools import find_packages, setup

package_name = "escort_brain_bridge"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hafsa Anwar",
    description="ROS 2 bridge to the EscortBot Brain API",
    license="MIT",
    entry_points={"console_scripts": ["brain_bridge = escort_brain_bridge.brain_bridge:main"]},
)
