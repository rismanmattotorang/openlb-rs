// SPDX-License-Identifier: GPL-3.0-or-later
//! The icons that the widgets need. They are in the program: the kit's own source for
//! browsers would fetch them from a server on the internet.

#![allow(missing_docs, reason = "the macro cannot document its struct")]

/// The logo of the program, 128 × 128 pixels as PNG; its source is `apps/gui/brand/icon.svg`.
pub const LOGO: &[u8] = include_bytes!("../../../brand/icon-128.png");

gpui_kit::assets::icon_assets!(
    pub Icons,
    [
        ALargeSmall, ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Asterisk, Ban,
        BatteryCharging, BatteryFull, BatteryLow, BatteryMedium, BatteryWarning, Battery,
        Bell, BookOpen, Bot, Building2, Calendar, CaseSensitive, ChartPie, Check,
        ChevronDown, ChevronLeft, ChevronRight, ChevronUp, ChevronsUpDown, CircleAlert,
        CircleCheck, CircleUser, CircleX, Close, Copy, Cpu, Dash, Delete, EllipsisVertical,
        Ellipsis, ExternalLink, EyeOff, Eye, FileText, File, FolderClosed, FolderOpen,
        Folder, Frame, GalleryVerticalEnd, Github, Globe, HardDrive, HeartOff, Heart, Inbox,
        Info, Inspector, LayoutDashboard, LoaderCircle, Loader, Map, Maximize, MemoryStick,
        Menu, Mic, Minimize, Minus, Moon, Network, Palette, PanelBottomOpen, PanelBottom,
        PanelLeftClose, PanelLeftOpen, PanelLeft, PanelRightClose, PanelRightOpen,
        PanelRight, Pause, Play, Plus, Redo2, Redo, RefreshCw, Replace, ResizeCorner,
        RotateCw, Search, Settings2, Settings, SortAscending, SortDescending,
        SquareTerminal, Square, StarFill, StarOff, Star, Sun, ThumbsDown, ThumbsUp,
        TriangleAlert, Undo2, Undo, User, WholeWord, WindowClose, WindowMaximize,
        WindowMinimize, WindowRestore,
    ]
);
