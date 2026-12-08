cmake_minimum_required(VERSION 3.10)
project(escort_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

# .srv and .action files become Python (and C++) classes at build time
rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/FindDestination.srv"
  "action/Escort.action"
)

ament_package()
