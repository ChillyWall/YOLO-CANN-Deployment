#pragma once

#include <fmt/format.h>
#include <iostream>

class ACLLogger {
public:
    void log(const std::string& msg) const {
        std::cout << fmt::format("[ACL] {}", msg) << std::endl;
    }
};