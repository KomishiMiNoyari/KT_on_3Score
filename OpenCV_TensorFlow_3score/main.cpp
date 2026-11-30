#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <filesystem>

int main() {
    std::string modelPath = "gesture_model.onnx";
    std::vector<std::string> classes = {"Thumb Up", "Shaka", "Index Up"};

    cv::dnn::Net net = cv::dnn::readNetFromONNX(modelPath);

    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cout << "Error: camera not found" << std::endl;
        return -1;
    }

    std::filesystem::create_directories("recorded_roi");

    cv::namedWindow("Camera", cv::WINDOW_AUTOSIZE);
    cv::namedWindow("Settings", cv::WINDOW_NORMAL);

    int hMin = 0, hMax = 22;
    int sMin = 45, sMax = 255;
    int vMin = 90, vMax = 255;
    int minArea = 4500;

    cv::createTrackbar("H min", "Settings", &hMin, 179);
    cv::createTrackbar("H max", "Settings", &hMax, 179);
    cv::createTrackbar("S min", "Settings", &sMin, 255);
    cv::createTrackbar("S max", "Settings", &sMax, 255);
    cv::createTrackbar("V min", "Settings", &vMin, 255);
    cv::createTrackbar("V max", "Settings", &vMax, 255);
    cv::createTrackbar("Min Area", "Settings", &minArea, 20000);

    bool isRecording = false;
    int photoCount = 0;
    int lastClassId = -1;
    int sameFrames = 0;

    cv::Mat frame, hsv, mask;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;

        double tStart = (double)cv::getTickCount();

        cv::cvtColor(frame, hsv, cv::COLOR_BGR2HSV);
        cv::inRange(hsv, cv::Scalar(hMin, sMin, vMin), cv::Scalar(hMax, sMax, vMax), mask);

        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        int bestIdx = -1;
        double maxArea = minArea;

        for (int i = 0; i < (int)contours.size(); i++) {
            double area = cv::contourArea(contours[i]);
            if (area > maxArea) {
                maxArea = area;
                bestIdx = i;
            }
        }

        if (bestIdx != -1) {
            cv::Rect box = cv::boundingRect(contours[bestIdx]);

            box.x -= 12;
            box.y -= 12;
            box.width += 24;
            box.height += 24;

            box = box & cv::Rect(0, 0, frame.cols, frame.rows);

            if (box.width > 10 && box.height > 10) {
                cv::Mat roi = frame(box);

                if (isRecording) {
                    std::string filename = "recorded_roi/img_" + std::to_string(photoCount) + ".png";
                    cv::imwrite(filename, roi);
                    photoCount++;
                }

                cv::Mat blob = cv::dnn::blobFromImage(roi, 1.0, cv::Size(128, 128), cv::Scalar(0, 0, 0), true, false);
                net.setInput(blob);
                cv::Mat output = net.forward();

                cv::Point maxLoc;
                double confidence;
                cv::minMaxLoc(output, nullptr, &confidence, nullptr, &maxLoc);
                int classId = maxLoc.x;

                if (classId == lastClassId) {
                    sameFrames++;
                } else {
                    lastClassId = classId;
                    sameFrames = 1;
                }

                if (sameFrames >= 3) {
                    std::string text = classes[classId] + " " + std::to_string((int)(confidence * 100)) + "%";
                    cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 2);
                    cv::putText(frame, text, cv::Point(box.x, std::max(box.y - 10, 25)),
                                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
                } else {
                    cv::rectangle(frame, box, cv::Scalar(0, 255, 255), 2);
                }
            }
        } else {
            lastClassId = -1;
            sameFrames = 0;
        }

        double fps = cv::getTickFrequency() / ((double)cv::getTickCount() - tStart);
        cv::putText(frame, "FPS: " + std::to_string((int)fps), cv::Point(15, frame.rows - 15),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);

        if (isRecording) {
            cv::circle(frame, cv::Point(25, 25), 8, cv::Scalar(0, 0, 255), -1);
            cv::putText(frame, "REC: " + std::to_string(photoCount), cv::Point(42, 32),
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 255), 2);
        }

        cv::imshow("Camera", frame);
        cv::imshow("Mask", mask);

        int key = cv::waitKey(1);
        if (key == 27) break;
        if (key == 'r' || key == 'R' || key == ' ') {
            isRecording = !isRecording;
        }
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}