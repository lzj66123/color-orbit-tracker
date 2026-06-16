#!/bin/bash

WORKSPACE=~/ros2_ws
PACKAGE_NAME=color_orbit_tracker_py
LAUNCH_FILE=color_orbit_tracker.launch.py

source_ros_env()
{
    source /opt/ros/jazzy/setup.bash
    if [ -f "$WORKSPACE/install/setup.bash" ]; then
        source "$WORKSPACE/install/setup.bash"
    fi
}

open_terminal()
{
    TITLE=$1
    CMD=$2

    if command -v gnome-terminal >/dev/null 2>&1; then
        gnome-terminal --title="$TITLE" -- bash -c "$CMD; echo; echo '窗口任务结束，按回车关闭...'; read"
    elif command -v xterm >/dev/null 2>&1; then
        xterm -T "$TITLE" -e "bash -c \"$CMD; echo; echo '窗口任务结束，按回车关闭...'; read\""
    else
        echo "未找到 gnome-terminal 或 xterm。"
        echo "请先安装：sudo apt install gnome-terminal"
    fi
}

build_and_launch()
{
    open_terminal "颜色识别环绕跟踪节点" "
        cd $WORKSPACE
        source /opt/ros/jazzy/setup.bash

        echo '检查重复包...'
        if [ -d $WORKSPACE/color_orbit_tracker_py ]; then
            echo '发现重复包：$WORKSPACE/color_orbit_tracker_py，正在删除...'
            rm -rf $WORKSPACE/color_orbit_tracker_py
        fi

        echo '清理旧缓存...'
        rm -rf build/$PACKAGE_NAME install/$PACKAGE_NAME log

        echo '开始编译...'
        colcon build --packages-select $PACKAGE_NAME

        echo '加载工作空间环境...'
        source install/setup.bash

        echo '启动颜色识别环绕跟踪节点...'
        ros2 launch $PACKAGE_NAME $LAUNCH_FILE
    "
}

open_image_view()
{
    open_terminal "图像识别窗口 /debug_image" "
        cd $WORKSPACE
        source /opt/ros/jazzy/setup.bash
        source install/setup.bash

        echo '打开 /debug_image 图像窗口...'
        ros2 run rqt_image_view rqt_image_view /debug_image
    "
}

open_rqt_graph()
{
    open_terminal "ROS2 节点树 rqt_graph" "
        cd $WORKSPACE
        source /opt/ros/jazzy/setup.bash
        source install/setup.bash

        echo '打开 ROS2 节点树...'
        ros2 run rqt_graph rqt_graph
    "
}

show_nodes_topics()
{
    open_terminal "节点和话题列表" "
        cd $WORKSPACE
        source /opt/ros/jazzy/setup.bash
        source install/setup.bash

        echo '=============================='
        echo '当前节点列表：'
        echo '=============================='
        ros2 node list

        echo
        echo '=============================='
        echo '当前话题列表：'
        echo '=============================='
        ros2 topic list

        echo
        echo '=============================='
        echo '话题详细信息：'
        echo '=============================='
        ros2 topic list -t
    "
}

echo_cmd_vel()
{
    open_terminal "速度指令 /cmd_vel" "
        cd $WORKSPACE
        source /opt/ros/jazzy/setup.bash
        source install/setup.bash

        echo '正在监听 /cmd_vel 速度指令...'
        ros2 topic echo /cmd_vel
    "
}

open_all()
{
    build_and_launch
    sleep 5
    open_image_view
    sleep 1
    open_rqt_graph
    sleep 1
    show_nodes_topics
    sleep 1
    echo_cmd_vel
}

while true
do
    clear
    echo "======================================"
    echo " ROS2 Jazzy 颜色识别环绕控制一键菜单"
    echo "======================================"
    echo "1. 编译并启动颜色识别环绕跟踪节点"
    echo "2. 打开图像识别窗口 /debug_image"
    echo "3. 查看节点树 rqt_graph"
    echo "4. 查看节点列表和话题列表"
    echo "5. 查看速度指令 /cmd_vel"
    echo "6. 一键全部打开"
    echo "0. 退出"
    echo "======================================"
    read -p "请输入选项编号: " choice

    case $choice in
        1)
            build_and_launch
            ;;
        2)
            open_image_view
            ;;
        3)
            open_rqt_graph
            ;;
        4)
            show_nodes_topics
            ;;
        5)
            echo_cmd_vel
            ;;
        6)
            open_all
            ;;
        0)
            echo "退出。"
            exit 0
            ;;
        *)
            echo "无效选项，请重新输入。"
            sleep 1
            ;;
    esac

    echo
    read -p "按回车返回菜单..."
done
