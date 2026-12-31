#pragma once

#include <atomic>
#include <cerrno>
#include <iostream>
#include <mutex>
#include <poll.h>
#include <string>
#include <termios.h>
#include <thread>
#include <unistd.h>

// Detached controllers have no keyboard. Never start a reader that would spin on EOF.
class Keyboard
{
public:
    Keyboard()
    {
        if (isatty(STDIN_FILENO) && tcgetattr(STDIN_FILENO, &original_) == 0) {
            start();
        }
    }

    ~Keyboard() { stop(); }

    void update()
    {
        const auto current = key();
        on_pressed = current != last_key_ && !current.empty();
        on_released = current != last_key_ && current.empty();
        last_key_ = current;
    }

    std::string key() const
    {
        std::lock_guard<std::mutex> lock(key_mutex_);
        return key_;
    }

    std::string getString(std::string slogan)
    {
        if (!reader_.joinable()) {
            return {};
        }
        stop();
        std::cout << slogan << std::endl;
        std::string line;
        std::getline(std::cin, line);
        start();
        return line;
    }

    bool on_pressed = false;
    bool on_released = false;

private:
    void start()
    {
        auto settings = original_;
        settings.c_lflag &= ~(ICANON | ECHO);
        if (tcsetattr(STDIN_FILENO, TCSANOW, &settings) == 0) {
            running_ = true;
            reader_ = std::thread(&Keyboard::readKeys, this);
        }
    }

    void stop()
    {
        if (reader_.joinable()) {
            running_ = false;
            reader_.join();
            tcsetattr(STDIN_FILENO, TCSANOW, &original_);
        }
    }

    void setKey(const std::string& value)
    {
        std::lock_guard<std::mutex> lock(key_mutex_);
        key_ = value;
    }

    void readKeys()
    {
        // Poll each byte so an incomplete arrow sequence cannot block shutdown.
        pollfd input{STDIN_FILENO, POLLIN, 0};
        int escape = 0;
        while (running_) {
            const int ready = poll(&input, 1, 80);
            if (ready < 0 && errno == EINTR) {
                continue;
            }
            if (ready == 0) {
                escape = 0;
                setKey("");
                continue;
            }
            char c;
            if (ready < 0 || !(input.revents & POLLIN) || read(STDIN_FILENO, &c, 1) <= 0) {
                break;
            }
            if (c == '\033') {
                escape = 1;
            } else if (escape == 1 && c == '[') {
                escape = 2;
            } else {
                if (escape == 2) {
                    static constexpr const char* arrows[] = {"up", "down", "right", "left"};
                    setKey(c >= 'A' && c <= 'D' ? arrows[c - 'A'] : "");
                } else {
                    setKey(std::string(1, c));
                }
                escape = 0;
            }
        }
        setKey("");
    }

    termios original_{};
    std::atomic<bool> running_{false};
    std::thread reader_;
    mutable std::mutex key_mutex_;
    std::string key_, last_key_;
};
