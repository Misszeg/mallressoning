#include "opencv2/opencv.hpp"
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <openvino/openvino.hpp>
#include <iostream>
#include <string>
#include <time.h>
#include <fstream>
#include <vector>
#include <random>
#include <algorithm>
#include <vector>
using namespace cv;
using namespace std;

#define DEBUG 1 // 调试开关
const vector<string> coconame = {
    "0",
    "1",
    "2",
    "3",
    "4",
    "5"
};
struct Resize
{
    cv::Mat resized_image;
    int dw;
    int dh;
};
struct Detection
{
    int class_id;
    float confidence;
    cv::Rect box;
    vector<Point2f> point;
};
Resize resi;
int WIDTH = 416;
int HEIGHT = 416;
float score_threshold = 0.25;
float nms_threshold = 0.9;
int class_num = 6;
int point_num = 5;
int point_Dimension = 2; // 2= x  y  3=x  y  可不可见
float rx, ry;
string model_path = "/home/girt/n_rune4/n_rune4/weights/best.xml";
float *change_image(Mat frame)
{
    float width = frame.cols;
    float height = frame.rows;
    cv::Size new_shape = cv::Size(WIDTH, HEIGHT);
    float r = float(new_shape.width / max(width, height));
    int new_unpadW = int(round(width * r));
    int new_unpadH = int(round(height * r));

    cv::resize(frame, resi.resized_image, cv::Size(new_unpadW, new_unpadH));
    resi.resized_image = resi.resized_image;
    resi.dw = new_shape.width - new_unpadW;
    resi.dh = new_shape.height - new_unpadH;
    // 填充空白
    cv::copyMakeBorder(resi.resized_image, resi.resized_image, 0, resi.dh, 0, resi.dw, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));

    rx = (float)frame.cols / (float)(resi.resized_image.cols - resi.dw);
    ry = (float)frame.rows / (float)(resi.resized_image.rows - resi.dh);
    float *input_data = (float *)resi.resized_image.data;

    return input_data;
}

void postprocess_img(Mat &frame, float *detections, ov::Shape &output_shape)
{
    Mat output_buffer(output_shape[1], output_shape[2], CV_32F, detections);
    // cout<<"output_buffer:"<<output_buffer<<endl;
    transpose(output_buffer, output_buffer); // 倒置

    vector<int> class_id;
    vector<float> class_scores;
    vector<Rect> boxes;
    vector<vector<float>> objects_keypoints;     //          20       =      4         6              10
    for (int i = 0; i < output_buffer.rows; i++) // output_buffer中有   x y w h 所有类别的置信度   关键点的x,y坐标
    {
        std::vector<float> result(&output_buffer.at<float>(i, 4), &output_buffer.at<float>(i, 4 + class_num)); // 取出类别的置信度
        auto max_idx = std::max_element(result.begin(), result.end());
        int cls_id = max_idx - result.begin();
        float score = *max_idx;

        if (score > score_threshold)
        {

            class_scores.push_back(score);
            //std::cout << "score=" << score << std::endl;
            class_id.push_back(cls_id);
            float cx = output_buffer.at<float>(i, 0);
            float cy = output_buffer.at<float>(i, 1);
            float w = output_buffer.at<float>(i, 2);
            float h = output_buffer.at<float>(i, 3);
            int left = int((cx - 0.5 * w) * rx);
            int top = int((cy - 0.5 * h) * ry);
            int width = int(w * rx);
            int height = int(h * ry);

            std::vector<float> keypoints;
            Mat kpts = output_buffer.row(i).colRange(4 + class_num, 4 + class_num + point_num * point_Dimension); // 取出关键点
            for (int i = 0; i < point_num; i++)
            {
                keypoints.push_back(kpts.at<float>(0, i * point_Dimension + 0) * rx);
                keypoints.push_back(kpts.at<float>(0, i * point_Dimension + 1) * ry);
                if(point_num == 3)
                {
                    keypoints.push_back(kpts.at<float>(0, i * point_Dimension + 2));
                }
                
            }
            boxes.push_back(Rect(left, top, width, height));
            objects_keypoints.push_back(keypoints);
        }
    }
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, class_scores, score_threshold, nms_threshold, indices);

    for (size_t i = 0; i < indices.size(); i++)
    {
#if DEBUG
        int index = indices[i];
        rectangle(frame, boxes[index], Scalar(0, 0, 255), 2, 8);
        string label = "Person:" + coconame[class_id[index]] + to_string(class_scores[index]);

        Size textSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, 0);
        Rect textBox(boxes[index].tl().x, boxes[index].tl().y - 15, textBox.width, textBox.height + 5);
        rectangle(frame, textBox, Scalar(0, 0, 255), FILLED);
        putText(frame, label, Point(boxes[index].tl().x, boxes[index].tl().y - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255));
        std::vector<float> object_keypoints = objects_keypoints[index];
        for (int i = 0; i < point_num; i++)
        {
            
            int x = clamp(int(object_keypoints[i * point_Dimension + 0]), 0, frame.cols);
            int y = clamp(int(object_keypoints[i * point_Dimension + 1]), 0, frame.rows);
            if(point_num == 3)
            {
                int z = clamp(int(object_keypoints[i * point_Dimension + 0]), 0, frame.cols);//被遮挡
            }
            // Draw point
            circle(frame, Point(x, y), 3, Scalar(0, 255, 255), -1);
        }
#endif
    }
}
void swap(ov::InferRequest *one, ov::InferRequest *two)
{
    ov::InferRequest three;
    three = *one;
    *one = *two;
    *two = three;
}
int main(int argc, char *argv[])
{
    Mat image;
    VideoCapture video("/home/girt/reasoning/red.avi");
    if (video.isOpened() == false)
    {
        cout << "error" << endl;
    }

    ov::Core core;//模型
    ov::CompiledModel compiled_model;//组合模型

    std::shared_ptr<ov::Model> model = core.read_model(model_path);
    ov::preprocess::PrePostProcessor ppp = ov::preprocess::PrePostProcessor(model);
    ppp.input().tensor().set_element_type(ov::element::u8).set_layout("NHWC").set_color_format(ov::preprocess::ColorFormat::RGB);
    ppp.input().preprocess().convert_element_type(ov::element::f32).convert_color(ov::preprocess::ColorFormat::RGB).scale({114, 114, 114}); // .scale({ 112, 112, 112 });
    ppp.input().model().set_layout("NCHW");
    ppp.output().tensor().set_element_type(ov::element::f32);
    model = ppp.build();
    
    compiled_model = core.compile_model(model, "GPU");
    // 两次推理请求，用于异步推理
    ov::InferRequest infer_request = compiled_model.create_infer_request();
    ov::InferRequest infer_request_Next = compiled_model.create_infer_request();
    auto input_port = compiled_model.input();

    // 获取第一帧图像
    video.read(image);
    // 前处理
    float *data = change_image(image);
    ov::Tensor input_tensor(input_port.get_element_type(), input_port.get_shape(), data);
    infer_request.set_input_tensor(input_tensor);

    static int fps = 0;
    static int frame = 0;//帧率
    auto time = std::chrono::steady_clock::now();
    while (video.isOpened())
    {
        auto time_start = std::chrono::steady_clock::now();
        // 对上一帧图像的推理
        infer_request.start_async();

        video.read(image);
        // 前处理
        float *data = change_image(image);
        ov::Tensor input_tensor(input_port.get_element_type(), input_port.get_shape(), data);
        infer_request_Next.set_input_tensor(input_tensor);

        // infer_request.infer();
        infer_request.wait();//等待读取

        const ov::Tensor &output_tensor = infer_request.get_output_tensor();
        ov::Shape output_shape = output_tensor.get_shape();
        float *detections = output_tensor.data<float>();
        swap(infer_request, infer_request_Next); // 交换
        
        // 后处理
        postprocess_img(image, detections, output_shape);

        auto time_predict = std::chrono::steady_clock::now();
        double dr_full_ms = std::chrono::duration<double, std::milli>(time_predict - time_start).count();
        cout << "[AUTOAIM] LATENCY: "
             << " Total: " << dr_full_ms << " ms" << endl;
        ++frame;
        if (std::chrono::duration<double, std::milli>(time_predict - time).count() > 1000)
        {
            fps = frame;
            frame = 0;
            time = std::chrono::steady_clock::now();
        }
        cout << "fps:" << fps << endl;

#if DEBUG
        cv::putText(image, "fps:" + to_string(fps), cv::Point(100, 100), cv::FONT_HERSHEY_DUPLEX, 1, cv::Scalar(255, 255, 255));
        imshow("1", image);
        waitKey(10);

#endif
    }

    return 0;
}
