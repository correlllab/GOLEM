cmake_minimum_required(VERSION 3.8)
project(golem_rviz)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(action_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rviz_common REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Widgets)

# Qt generates the signal code of the headers listed with the library.
set(CMAKE_AUTOMOC ON)

# The plugin library RViz loads the panel from (plugins.xml).
add_library(${PROJECT_NAME} SHARED
  src/operator_panel.cpp
  src/status.cpp
  include/golem_rviz/operator_panel.hpp)
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
ament_target_dependencies(${PROJECT_NAME}
  action_msgs geometry_msgs pluginlib rcl_interfaces rclcpp rviz_common sensor_msgs std_msgs
  std_srvs)
target_link_libraries(${PROJECT_NAME} Qt5::Widgets)
# Qt's `emit` and `slots` macros would clash with ROS headers.
target_compile_definitions(${PROJECT_NAME} PRIVATE QT_NO_KEYWORDS)
pluginlib_export_plugin_description_file(rviz_common plugins.xml)
install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  # When the engage button unlocks, and how a log entry reads.
  ament_add_gtest(test_status test/test_status.cpp)
  target_link_libraries(test_status ${PROJECT_NAME})
  # The panel's buttons against fake services, without a display.
  ament_add_gtest(test_operator_panel test/test_operator_panel.cpp
    ENV QT_QPA_PLATFORM=offscreen ROS_DOMAIN_ID=96)
  target_link_libraries(test_operator_panel ${PROJECT_NAME})
endif()

ament_package()
